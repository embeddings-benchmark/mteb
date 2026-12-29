from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from datasets import Dataset
from sklearn.metrics import average_precision_score

from mteb._evaluators import PairClassificationEvaluator
from mteb.abstasks._statistics_calculation import (
    calculate_label_statistics,
    calculate_pair_modality_statistics,
)
from mteb.abstasks.abstask import (
    AbsTask,
    _input_column_modalities,
    _pair_content_columns,
)
from mteb.models.model_meta import ScoringFunction
from mteb.models.models_protocols import EncoderProtocol
from mteb.types.statistics import PairClassificationDescriptiveStatistics

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from datasets import DatasetDict
    from numpy.typing import NDArray

    from mteb._evaluators.pair_classification_evaluator import (
        PairClassificationDistances,
    )
    from mteb.models.models_protocols import MTEBModels
    from mteb.timing import TimingStack
    from mteb.types import EncodeKwargs, Modalities, PromptType

logger = logging.getLogger(__name__)


class AbsTaskPairClassification(AbsTask):
    """Abstract class for PairClassificationTasks

    The similarity is computed between pairs and the results are ranked. Average precision
    is computed to measure how well the methods can be used for pairwise pair classification.

    Attributes:
        dataset: A HuggingFace dataset containing the data for the task. Should contain the following columns: sentence1, sentence2, labels.
        input1_column_name: The name of the column containing the first sentence in the pair.
        input2_column_name: The name of the column containing the second sentence in the pair.
        label_column_name: The name of the column containing the labels for the pairs. Labels should be 0 or 1.
        abstask_prompt: Prompt to use for the task for instruction model if not prompt is provided in TaskMetadata.prompt.
        input1_prompt_type: Type of prompt of first input. Used for asymmetric tasks.
        input2_prompt_type: Type of prompt of second input. Used for asymmetric tasks.
    """

    abstask_prompt = "Retrieve text that are semantically similar to the given text."
    input1_column_name: str | Mapping[str, Modalities] = "sentence1"
    input2_column_name: str | Mapping[str, Modalities] = "sentence2"
    label_column_name: str = "labels"
    input1_prompt_type: PromptType | None = None
    input2_prompt_type: PromptType | None = None

    def _get_content_columns(self) -> dict[str, Modalities]:
        return _pair_content_columns(
            (self.input1_column_name, self.input2_column_name), self.modalities
        )

    def _legacy_pair_columns(self, data_split: object) -> dict[str, Any] | None:
        if isinstance(data_split, list):
            if len(data_split) != 1:
                return None
            row = data_split[0]
        elif isinstance(data_split, Dataset) and len(data_split) == 1:
            row = data_split[0]
        elif isinstance(data_split, dict):
            row = data_split
        else:
            return None
        labels = row[self.label_column_name]
        if isinstance(labels, list):
            return dict(row)
        return None

    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: Dataset,
        *,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> dict[str, float]:
        if not isinstance(model, EncoderProtocol):
            raise TypeError("Expected model to be an instance of EncoderProtocol")

        if self.metadata.modalities == ["text"]:
            # for compatibility with v1 version where datasets were stored in a single row
            legacy_columns = self._legacy_pair_columns(data_split)
            if legacy_columns is not None:
                data_split = Dataset.from_dict(legacy_columns)
        evaluator = PairClassificationEvaluator(
            data_split,
            input1_column_name=self.input1_column_name,
            input2_column_name=self.input2_column_name,
            task_metadata=self.metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            input1_prompt_type=self.input1_prompt_type,
            input2_prompt_type=self.input2_prompt_type,
            timer=timer,
            **kwargs,
        )
        similarity_scores = evaluator(
            model,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
        )

        if prediction_folder:
            self._save_task_predictions(
                similarity_scores,
                model,
                prediction_folder,
                encode_kwargs=encode_kwargs,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )
        return self._compute_metrics(
            similarity_scores, data_split[self.label_column_name]
        )

    def _compute_metrics(
        self, similarity_scores: PairClassificationDistances, labels: list[int]
    ) -> dict[str, float]:
        logger.info("Computing metrics...")
        np_labels: NDArray[np.int64] = np.asarray(labels, dtype=np.int64)
        output_scores = {}
        max_scores = defaultdict(list)
        for short_name, scores, reverse in [
            ("similarity", similarity_scores["similarity_scores"], True),
            (ScoringFunction.COSINE.value, similarity_scores["cosine_scores"], True),
            (
                ScoringFunction.MANHATTAN.value,
                similarity_scores["manhattan_distances"],
                False,
            ),
            (
                ScoringFunction.EUCLIDEAN.value,
                similarity_scores["euclidean_distances"],
                False,
            ),
            (ScoringFunction.DOT_PRODUCT.value, similarity_scores["dot_scores"], True),
        ]:
            metrics = self._compute_metrics_values(scores, np_labels, reverse)
            for metric_name, metric_value in metrics.items():
                output_scores[f"{short_name}_{metric_name}"] = metric_value
                max_scores[metric_name].append(metric_value)

        for metric in max_scores:
            if metric in ["f1", "ap", "precision", "recall", "accuracy"]:  # noqa: PLR6201
                output_scores[f"max_{metric}"] = max(max_scores[metric])
        return output_scores

    def _calculate_descriptive_statistics_from_split(
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
        num_proc: int | None = None,
    ) -> PairClassificationDescriptiveStatistics:
        if hf_subset:
            dataset = self.dataset[hf_subset][split]
        elif compute_overall:
            dataset = defaultdict(list)
            for hf_subset in self.metadata.eval_langs:  # noqa: PLR1704
                cur_dataset = self.dataset[hf_subset][split]
                legacy_columns = self._legacy_pair_columns(cur_dataset)
                if legacy_columns is not None:
                    for key, value in legacy_columns.items():
                        dataset[key].extend(value)
                else:
                    for row in cur_dataset:
                        for k, v in row.items():
                            dataset[k].append(v)
        else:
            dataset = self.dataset[split]

        legacy_columns = self._legacy_pair_columns(dataset)
        if legacy_columns is not None:
            dataset = legacy_columns

        def _get_col_data(col: str) -> list[Any]:
            return list(dataset[col])

        labels = _get_col_data(self.label_column_name)
        n = len(labels)

        modalities = self.metadata.modalities
        col_modalities1 = _input_column_modalities(self.input1_column_name, modalities)
        col_modalities2 = _input_column_modalities(self.input2_column_name, modalities)

        pair_stats = calculate_pair_modality_statistics(
            col_modalities1,
            col_modalities2,
            _get_col_data,
            n,
            max_workers=num_proc,
        )
        number_of_characters = None

        if (
            pair_stats["text1_statistics"] is not None
            and pair_stats["text2_statistics"] is not None
        ):
            number_of_characters = (
                pair_stats["text1_statistics"]["total_text_length"]
                + pair_stats["text2_statistics"]["total_text_length"]
            )
        elif pair_stats["text1_statistics"] is not None:
            number_of_characters = pair_stats["text1_statistics"]["total_text_length"]
        elif pair_stats["text2_statistics"] is not None:
            number_of_characters = pair_stats["text2_statistics"]["total_text_length"]

        return PairClassificationDescriptiveStatistics(
            num_samples=n,
            unique_pairs=pair_stats["unique_pairs"],
            number_of_characters=number_of_characters,
            text1_statistics=pair_stats["text1_statistics"],
            image1_statistics=pair_stats["image1_statistics"],
            audio1_statistics=pair_stats["audio1_statistics"],
            video1_statistics=pair_stats["video1_statistics"],
            text2_statistics=pair_stats["text2_statistics"],
            image2_statistics=pair_stats["image2_statistics"],
            audio2_statistics=pair_stats["audio2_statistics"],
            video2_statistics=pair_stats["video2_statistics"],
            labels_statistics=calculate_label_statistics(labels),
        )

    def _push_dataset_to_hub(
        self,
        repo_name: str,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        # previously pair classification datasets were stored in a single row
        if self.dataset is None:
            # overall this shouldn't happen as we check for dataset before pushing to hub
            # added here for type checking purposes
            raise RuntimeError(
                "Dataset not loaded. To load dataset run `task.load_data()`."
            )
        subsets = (
            list(self.dataset.values())
            if self.metadata.is_multilingual
            else [cast("DatasetDict", self.dataset)]  # ty: ignore[disjoint-cast]
        )
        for splits in subsets:
            for split, data in splits.items():
                legacy_columns = self._legacy_pair_columns(data)
                if legacy_columns is not None:
                    # the single row holds each column as a list
                    splits[split] = Dataset.from_dict(legacy_columns)
        if isinstance(self.input1_column_name, str):
            cols1 = [self.input1_column_name]
        else:
            cols1 = list(self.input1_column_name)
        if isinstance(self.input2_column_name, str):
            cols2 = [self.input2_column_name]
        else:
            cols2 = list(self.input2_column_name)
        self._upload_dataset_to_hub(
            repo_name,
            [*cols1, *cols2, self.label_column_name],
            num_proc=num_proc,
            **kwargs,
        )

    def _compute_metrics_values(
        self,
        scores: list[float],
        labels: NDArray[np.int64],
        high_score_more_similar: bool,
    ) -> dict[str, float]:
        """Compute the metrics for the given scores and labels.

        Args:
            scores: The similarity/dissimilarity scores for the pairs, specified as an array of shape (n_pairs, ).
            labels: The labels for the pairs, specified as an array of shape (n_pairs, ).
            high_score_more_similar: If true, then the higher the score, the more similar the pairs are.

        Returns:
            The metrics for the given scores and labels.
        """
        rows = sorted(
            zip(scores, labels, strict=True),
            key=lambda x: x[0],
            reverse=high_score_more_similar,
        )
        acc, acc_threshold = self._find_best_acc_and_threshold(rows, labels)
        (
            f1,
            precision,
            recall,
            f1_threshold,
        ) = self._find_best_f1_and_threshold(rows, labels)
        ap = average_precision_score(
            labels, np.array(scores) * (1 if high_score_more_similar else -1)
        )

        return dict(
            accuracy=float(acc),
            f1=float(f1),
            precision=float(precision),
            recall=float(recall),
            ap=float(ap),
        )

    def _find_best_acc_and_threshold(  # noqa: PLR6301
        self,
        rows: list[tuple[float, Any]],
        labels: NDArray[np.int64],
    ) -> tuple[float, float]:
        positive_so_far = 0
        remaining_negatives = sum(labels == 0)
        # start from the threshold that predicts every pair as negative
        max_acc = remaining_negatives / len(labels)
        best_threshold = -1.0

        # the cut after the last row predicts every pair as positive
        for i in range(len(rows)):
            score, label = rows[i]
            if label == 1:
                positive_so_far += 1
            else:
                remaining_negatives -= 1

            # a threshold can't split tied scores, otherwise their row order leaks into the metric
            is_last = i == len(rows) - 1
            if not is_last and score == rows[i + 1][0]:
                continue

            acc = (positive_so_far + remaining_negatives) / len(labels)
            if acc > max_acc:
                max_acc = acc
                best_threshold = score if is_last else (score + rows[i + 1][0]) / 2
        return max_acc, best_threshold

    def _find_best_f1_and_threshold(  # noqa: PLR6301
        self,
        rows: list[tuple[float, Any]],
        labels: NDArray[np.int64],
    ) -> tuple[float, float, float, float]:
        best_f1 = best_precision = best_recall = 0.0
        threshold = 0.0
        ncorrect = 0
        total_num_duplicates = sum(labels)

        # the cut after the last row predicts every pair as positive
        for i, (score, label) in enumerate(rows):
            if label == 1:
                ncorrect += 1

            # a threshold can't split tied scores, otherwise their row order leaks into the metric
            is_last = i == len(rows) - 1
            if not is_last and score == rows[i + 1][0]:
                continue

            if ncorrect > 0:
                # i is 0-based, so i + 1 is the number of rows extracted so far
                precision = ncorrect / (i + 1)
                recall = ncorrect / total_num_duplicates
                f1 = 2 * precision * recall / (precision + recall)
                if f1 > best_f1:
                    best_f1 = f1
                    best_precision = precision
                    best_recall = recall
                    threshold = score if is_last else (score + rows[i + 1][0]) / 2

        return best_f1, best_precision, best_recall, threshold
