from __future__ import annotations

import itertools
import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from datasets import DatasetDict
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, label_ranking_average_precision_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from typing_extensions import override

from mteb._create_dataloaders import create_dataloader
from mteb._evaluators.classification_metrics import hamming_score
from mteb._fast_column import fast_column_to_list
from mteb.models import EncoderProtocol
from mteb.similarity_functions import _to_numpy_compatible

from .abstask import _multilabel_subsampling
from .classification import AbsTaskClassification

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from mteb._evaluators.sklearn_evaluator import SklearnModelProtocol
    from mteb.models import MTEBModels
    from mteb.timing import TimingStack
    from mteb.types import Array, EncodeKwargs

logger = logging.getLogger(__name__)

# Set as `evaluator_model` for new tasks with a linear classifier. Without the scaling, the regularization depends on
# the length of the embeddings, and normalized ones get almost no positive predictions.
SCALED_LOGISTIC_REGRESSION = MultiOutputClassifier(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
)


def _evaluate_classifier(
    embeddings_train: Array,
    y_train: NDArray[np.integer],
    embeddings_test: Array,
    classifier: SklearnModelProtocol,
) -> tuple[NDArray[np.integer | np.floating], SklearnModelProtocol]:
    classifier_copy: SklearnModelProtocol = clone(classifier)
    classifier_copy.fit(embeddings_train, y_train)
    return classifier_copy.predict(embeddings_test), classifier_copy


class MultilabelClassificationMetrics(TypedDict):
    """Scores for multilabel classification tasks.

    Attributes:
        accuracy: Accuracy of the classifier.
        lrap: Label Ranking Average Precision (LRAP) score.
        f1: Macro F1 score.
        hamming: Hamming score (label-based accuracy).
    """

    accuracy: float
    lrap: float
    f1: float
    hamming: float


class FullMultilabelClassificationMetrics(MultilabelClassificationMetrics):
    """Extended scores for multilabel classification tasks.

    Attributes:
        scores_per_experiment: List of individual experiment scores.
    """

    scores_per_experiment: list[MultilabelClassificationMetrics]


class AbsTaskMultilabelClassification(AbsTaskClassification):
    """Abstract class for multioutput classification tasks

    Attributes:
        dataset: Huggingface dataset containing the data for the task. Dataset must contain columns specified by input_column_name and label_column_name.
            Input column must contain the text or image to be classified, and label column must contain a list of labels for each example.
        input_column_name: Name of the column containing the input text.
        label_column_name: Name of the column containing the labels.
        samples_per_label: Number of samples to use pr. label. These samples are embedded and a classifier is fit using the labels and samples.
        max_eval_samples: Evaluation splits with more rows than this are cut to this many rows with iterative stratification over the labels. `None` scores the whole split.
        evaluator_model: Classifier to use for evaluation. Must implement the SklearnModelProtocol.
            Use `SCALED_LOGISTIC_REGRESSION` for a linear classifier.
    """

    evaluator_model: SklearnModelProtocol = KNeighborsClassifier(n_neighbors=5)
    input_column_name = "text"
    label_column_name: str = "label"
    max_eval_samples: int | None = 3000

    @override
    def _evaluate_subset(  # type: ignore[override]  # noqa: PLR0914
        self,
        model: MTEBModels,
        data_split: DatasetDict,
        *,
        encode_kwargs: EncodeKwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> FullMultilabelClassificationMetrics:  # ty: ignore[incompatible-method-override]
        self._reset_rng()
        if not isinstance(model, EncoderProtocol):
            raise TypeError("Expected model to be an instance of EncoderProtocol")

        if isinstance(data_split, DatasetDict):
            select_columns = (
                [self.input_column_name, self.label_column_name]
                if isinstance(self.input_column_name, str)
                else [*self.input_column_name, self.label_column_name]
            )
            data_split = data_split.select_columns(select_columns)
        train_split = data_split[self.train_split]
        eval_split = data_split[hf_split]

        logger.info(
            "Running multilabel classification task - Sampling training data..."
        )
        scores = []
        # Bootstrap sample indices from training set for each experiment
        train_labels = fast_column_to_list(train_split, self.label_column_name)
        train_samples = []
        for _ in range(self.n_experiments):
            sample_indices, _ = self._undersample_data_indices(
                train_labels, self.samples_per_label, None
            )
            train_samples.append(sample_indices)
        # Encode all unique sentences at the indices
        unique_train_indices = list(set(itertools.chain.from_iterable(train_samples)))
        unique_train_dataset = train_split.select(unique_train_indices).select_columns(
            self.input_column_name
        )
        dataloader_train = create_dataloader(
            unique_train_dataset,
            task_metadata=self.metadata,
            input_column=self.input_column_name,
            num_proc=num_proc,
            **encode_kwargs,
        )

        with timer(
            "Encoding training samples",
            split=hf_split,
            subset=hf_subset,
            log_message="Running multilabel classification - Encoding training set...",
        ):
            _unique_train_embeddings = model.encode(
                dataloader_train,
                task_metadata=self.metadata,
                hf_split=self.train_split,
                hf_subset=hf_subset,
                **encode_kwargs,
            )
        unique_train_embeddings = dict(
            zip(
                unique_train_indices,
                _to_numpy_compatible(_unique_train_embeddings),
                strict=True,
            )
        )
        test_dataset = eval_split
        if (
            self.max_eval_samples is not None
            and len(eval_split) > self.max_eval_samples
        ):
            test_dataset = _multilabel_subsampling(
                DatasetDict({hf_split: eval_split}),
                seed=self.seed,
                splits=[hf_split],
                label=self.label_column_name,
                n_samples=self.max_eval_samples,
            )[hf_split]

        dataloader_test = create_dataloader(
            test_dataset.select_columns(self.input_column_name),
            task_metadata=self.metadata,
            input_column=self.input_column_name,
            num_proc=num_proc,
            **encode_kwargs,
        )

        with timer(
            "Encoding test samples",
            split=hf_split,
            subset=hf_subset,
            log_message="Running multilabel classification - Encoding test set...",
        ):
            X_test = _to_numpy_compatible(
                model.encode(
                    dataloader_test,
                    task_metadata=self.metadata,
                    hf_split=hf_split,
                    hf_subset=hf_subset,
                    **encode_kwargs,
                )
            )
        binarizer = MultiLabelBinarizer()
        y_test = binarizer.fit_transform(
            fast_column_to_list(test_dataset, self.label_column_name)
        )

        all_predictions = []
        with timer(
            "Scoring",
            split=hf_split,
            subset=hf_subset,
            log_message="Running multilabel classification - Evaluating classifiers...",
        ):
            for i, sample_indices in enumerate(train_samples):
                msg = f"Running experiment ({i}/{self.n_experiments})"
                with timer(
                    msg,
                    split=hf_split,
                    subset=hf_subset,
                    log_message=msg,
                ):
                    X_train = np.stack(
                        [unique_train_embeddings[idx] for idx in sample_indices]
                    )
                    sampled_train_split = train_split.select(sample_indices)
                    y_train = fast_column_to_list(
                        sampled_train_split, self.label_column_name
                    )
                    y_train = binarizer.transform(y_train)
                    y_pred, current_classifier = _evaluate_classifier(
                        X_train, y_train, X_test, self.evaluator_model
                    )
                    if prediction_folder:
                        all_predictions.append(y_pred.tolist())

                    scores_exp = self._calculate_scores(
                        y_test, y_pred, X_test, current_classifier
                    )
                    scores.append(scores_exp)

        if prediction_folder:
            self._save_task_predictions(
                all_predictions,
                model,
                prediction_folder,
                encode_kwargs=encode_kwargs,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )

        avg_scores: dict[str, np.floating[Any]] = {
            k: np.mean([s[k] for s in scores])  # type: ignore[literal-required]  # ty: ignore[non-literal-typed-dict-key]
            for k in scores[0]
        }
        logger.info("Running multilabel classification - Finished.")
        return FullMultilabelClassificationMetrics(  # type: ignore[no-any-return]  # ty: ignore[missing-typed-dict-key]
            scores_per_experiment=scores,
            **avg_scores,  # type: ignore[typeddict-item]
        )

    def _calculate_scores(  # type: ignore[override]  # noqa: PLR6301
        self,
        y_test: NDArray[np.integer],
        y_pred: NDArray[np.integer | np.floating],
        x_test_embedding: Array,
        current_classifier: SklearnModelProtocol,
    ) -> MultilabelClassificationMetrics:  # ty: ignore[incompatible-method-override]
        accuracy = current_classifier.score(x_test_embedding, y_test)
        if isinstance(current_classifier, MultiOutputClassifier):
            predictions = current_classifier.predict_proba(x_test_embedding)
            all_probs = [emb[:, 1] for emb in predictions]

            y_score = np.stack(all_probs, axis=1)  # shape: (n_samples, n_labels)
            lrap = label_ranking_average_precision_score(y_test, y_score)
        else:
            lrap = label_ranking_average_precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        hamming = hamming_score(y_test, y_pred)
        return MultilabelClassificationMetrics(
            accuracy=accuracy,
            lrap=lrap,
            f1=f1,
            hamming=hamming,
        )

    def _undersample_data_indices(
        self, y: list[list[int]], samples_per_label: int, idxs: list[int] | None = None
    ) -> tuple[list[int], list[int]]:
        """Undersample data to have samples_per_label samples of each label.

        Currently ensures that each label has at least samples_per_label samples.

        Returns:
            A tuple containing:
                - List of sampled indices.
                - List of all indices after shuffling.
        """
        sample_indices = []
        if idxs is None:
            idxs = list(np.arange(len(y)))
        self.np_rng.shuffle(idxs)
        label_counter: dict[int, int] = defaultdict(int)
        # stop once every label's quota is filled
        satisfied_labels: set[int] = set()
        remaining = len(set(itertools.chain.from_iterable(y)))
        for i in idxs:
            if any((label_counter[label] < samples_per_label) for label in y[i]):
                sample_indices.append(i)
                for label in y[i]:
                    label_counter[label] += 1
                    if (
                        label_counter[label] >= samples_per_label
                        and label not in satisfied_labels
                    ):
                        satisfied_labels.add(label)
                        remaining -= 1
                if remaining == 0:
                    break
        return sample_indices, idxs
