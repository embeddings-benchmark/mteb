from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, ClassVar, TypedDict, cast

import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from mteb._evaluators import BitextMiningEvaluator
from mteb.abstasks._statistics_calculation import calculate_text_statistics
from mteb.abstasks._uncertainty import bootstrap_uncertainty
from mteb.abstasks.abstask import AbsTask
from mteb.models import EncoderProtocol
from mteb.timing import TimingStack
from mteb.types.statistics import BitextDescriptiveStatistics

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

    from mteb.models import MTEBModels
    from mteb.types import EncodeKwargs, HFSubset, Modalities, ScoresDict

logger = logging.getLogger(__name__)


class BitextMiningMetrics(TypedDict):
    """Metrics for BitextMining tasks

    Attributes:
        precision: Precision of the model.
        recall: Recall of the model.
        f1: F1 score of the model.
        accuracy: Accuracy of the model.
    """

    precision: float
    recall: float
    f1: float
    accuracy: float


class AbsTaskBitextMining(AbsTask):
    """Abstract class for BitextMining tasks

    The similarity is computed between pairs and the results are ranked.

    Attributes:
        dataset: A HuggingFace dataset containing the data for the task. It must contain the following columns sentence1 and sentence2 for the two texts to be compared.
        parallel_subsets: If true task language pairs should be in one split as column names, otherwise each language pair should be a subset.
        abstask_prompt: Prompt to use for the task for instruction model if not prompt is provided in TaskMetadata.prompt.
    """

    parallel_subsets = False
    abstask_prompt = "Retrieve parallel sentences."
    _DEFAULT_PAIR: ClassVar[list[tuple[str, str]]] = [("sentence1", "sentence2")]

    def evaluate(
        self,
        model: MTEBModels,
        split: str = "test",
        subsets_to_run: list[HFSubset] | None = None,
        *,
        encode_kwargs: EncodeKwargs,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ) -> Mapping[HFSubset, ScoresDict]:
        """Added load for "parallel" datasets"""
        if not isinstance(model, EncoderProtocol):
            raise TypeError("Expected model to be an instance of EncoderProtocol")

        if not self.data_loaded:
            self.load_data(num_proc=num_proc)

        hf_subsets = self.hf_subsets

        # If subsets_to_run is specified, filter the hf_subsets accordingly
        if subsets_to_run is not None:
            hf_subsets = [s for s in hf_subsets if s in subsets_to_run]

        timer = timer or TimingStack()

        if self.dataset is None:
            raise ValueError("Dataset is not loaded.")

        scores: dict[HFSubset, BitextMiningMetrics] = {}
        if self.parallel_subsets:
            scores = self._evaluate_subset(  # type: ignore[assignment]
                model,
                # parallel tasks store a Dataset per split, with a column per language
                cast("Dataset", self.dataset[split]),
                parallel=True,
                # Use only requested pairs so cache resumes do not recompute cached subsets
                parallel_hf_subsets=hf_subsets,
                hf_split=split,
                hf_subset="parallel",
                encode_kwargs=encode_kwargs,
                prediction_folder=prediction_folder,
                num_proc=num_proc,
                timer=timer,
                **kwargs,
            )  # ty: ignore[invalid-assignment]
        else:
            for hf_subset in hf_subsets:
                logger.info(
                    f"Task: {self.metadata.name}, split: {split}, subset: {hf_subset}. Running..."
                )

                if hf_subset not in self.dataset and hf_subset == "default":
                    # monolingual tasks store a DatasetDict keyed by split directly
                    data_split = cast("Dataset", self.dataset[split])
                else:
                    data_split = self.dataset[hf_subset][split]
                scores[hf_subset] = self._evaluate_subset(  # type: ignore[assignment]
                    model,
                    data_split,
                    hf_split=split,
                    hf_subset=hf_subset,
                    encode_kwargs=encode_kwargs,
                    prediction_folder=prediction_folder,
                    num_proc=num_proc,
                    timer=timer,
                    **kwargs,
                )  # ty: ignore[invalid-assignment]

        return scores

    def _get_content_columns(self) -> dict[str, Modalities]:
        # for parallel subsets the columns are the languages of each pair, otherwise sentence1/sentence2
        return {
            column: "text"
            for pair in self._get_pairs(self.parallel_subsets)
            for column in pair
        }

    def _get_pairs(
        self, parallel: bool, hf_subsets: list[HFSubset] | None = None
    ) -> list[tuple[str, str]]:
        pairs = self._DEFAULT_PAIR
        if parallel:
            # each subset of a parallel task is a language pair, e.g. "eng_Latn-fra_Latn"
            subsets = self.hf_subsets if hf_subsets is None else hf_subsets
            pairs = []
            for langpair in subsets:
                lang1, lang2 = langpair.split("-")
                pairs.append((lang1, lang2))
        return pairs

    def _evaluate_subset(  # type: ignore[override]  # noqa: PLR0913
        self,
        model: EncoderProtocol,
        data_split: Dataset,
        *,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        prediction_folder: Path | None = None,
        parallel: bool = False,
        parallel_hf_subsets: list[HFSubset] | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> BitextMiningMetrics | dict[str, BitextMiningMetrics]:  # ty: ignore[incompatible-method-override]
        pairs = self._get_pairs(parallel, parallel_hf_subsets)

        evaluator = BitextMiningEvaluator(
            data_split,
            task_metadata=self.metadata,
            pair_columns=pairs,
            hf_split=hf_split,
            hf_subset=hf_subset,
            timer=timer,
            **kwargs,
        )
        # NOTE: used only by BUCC
        gold = (
            list(zip(range(len(data_split)), range(len(data_split)), strict=True))
            if "gold" not in data_split
            else data_split["gold"]
        )

        neighbours = evaluator(model, encode_kwargs=encode_kwargs, num_proc=num_proc)

        if prediction_folder:
            self._save_task_predictions(
                neighbours,
                model,
                prediction_folder,
                encode_kwargs=encode_kwargs,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )

        if parallel:
            parallel_metrics = {}
            for keys, nearest_neighbors in neighbours.items():
                parallel_metrics[keys] = self._compute_metrics(nearest_neighbors, gold)

            for v in parallel_metrics.values():
                self._add_main_score(v)
            return parallel_metrics
        def_pair_str = "-".join(self._DEFAULT_PAIR[0])
        metrics = self._compute_metrics(neighbours[def_pair_str], gold)
        self._add_main_score(metrics)
        return metrics

    @staticmethod
    def _weighted_multiclass_metrics(
        labels_arr: NDArray[np.intp],
        predictions_arr: NDArray[np.intp],
    ) -> dict[str, float]:
        """Fast O(n) exact equivalent of sklearn weighted precision/recall/f1/accuracy."""
        n = labels_arr.shape[0]
        if n == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}
        correct_mask = predictions_arr == labels_arr
        accuracy = float(correct_mask.mean())
        if int(np.min(labels_arr)) < 0 or int(np.min(predictions_arr)) < 0:
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels_arr, predictions_arr, average="weighted", zero_division=0
            )
            return {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "accuracy": accuracy,
            }
        num_classes = max(int(np.max(labels_arr)), int(np.max(predictions_arr))) + 1
        support = np.bincount(labels_arr, minlength=num_classes)
        pred_count = np.bincount(predictions_arr, minlength=num_classes)
        tp = np.bincount(labels_arr[correct_mask], minlength=num_classes)
        precision = float(
            np.sum(
                support
                * np.divide(
                    tp,
                    pred_count,
                    out=np.zeros_like(tp, dtype=np.float64),
                    where=pred_count > 0,
                )
            )
            / n
        )
        denom = support + pred_count
        f1 = float(
            np.sum(
                support
                * np.divide(
                    2.0 * tp,
                    denom,
                    out=np.zeros_like(tp, dtype=np.float64),
                    where=denom > 0,
                )
            )
            / n
        )
        return {
            "precision": precision,
            "recall": accuracy,
            "f1": f1,
            "accuracy": accuracy,
        }

    def _compute_metrics(
        self,
        nearest_neighbors: list[dict[str, float]],
        gold: list[tuple[int, int]],
    ) -> BitextMiningMetrics:
        predictions = [x["corpus_id"] for x in nearest_neighbors]
        labels = [gold[i][1] for i in range(len(nearest_neighbors))]
        n = len(labels)

        if labels == list(range(n)):
            # Identity gold (query i's match is corpus row i), true for every
            # bitext task except BUCC. Closed form equivalent to sklearn's
            # weighted precision/recall/f1/accuracy, without its per-call overhead.
            predictions_arr = np.asarray(predictions, dtype=np.intp)
            correct_mask = predictions_arr == np.arange(n)
            pred_count = np.bincount(predictions_arr, minlength=n)[:n]
            accuracy = float(correct_mask.mean())
            precision = float((correct_mask / np.maximum(pred_count, 1)).sum() / n)
            recall = accuracy  # weighted recall always equals accuracy (multiclass)
            f1 = (
                float((2.0 / (1.0 + pred_count[correct_mask])).sum() / n)
                if correct_mask.any()
                else 0.0
            )
            result: dict[str, float] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy,
            }
        else:
            # General fallback (e.g. BUCC's non-identity gold mapping).
            logger.info("Computing metrics...")
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels, predictions, average="weighted", zero_division=0
            )
            result = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "accuracy": float(accuracy_score(labels, predictions)),
            }

        if self.compute_uncertainty:
            labels_arr = np.asarray(labels, dtype=np.intp)
            preds_arr = np.asarray(predictions, dtype=np.intp)
            result.update(
                bootstrap_uncertainty(
                    lambda idx: self._weighted_multiclass_metrics(
                        labels_arr[idx], preds_arr[idx]
                    ),
                    n,
                    n_bootstrap=self.uncertainty_n_bootstrap,
                    confidence_level=self.uncertainty_confidence_level,
                    seed=self.seed,
                    point_estimates=result,
                )
            )
        return cast("BitextMiningMetrics", result)

    def _calculate_descriptive_statistics_from_split(
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
        num_proc: int | None = None,
    ) -> BitextDescriptiveStatistics:
        pairs_cols = self._get_pairs(self.parallel_subsets)
        sentence1: list[str]
        sentence2: list[str]
        if hf_subset:
            if self.parallel_subsets:
                sent_1, sent_2 = hf_subset.split("-")
                # parallel and monolingual tasks store a DatasetDict keyed by split directly
                ds = cast("Dataset", self.dataset[split])
                sentence1 = ds[sent_1]
                sentence2 = ds[sent_2]
            else:
                sent_1, sent_2 = pairs_cols[0]
                sentence1 = self.dataset[hf_subset][split][sent_1]
                sentence2 = self.dataset[hf_subset][split][sent_2]
        elif compute_overall:
            sentence1, sentence2 = [], []
            if self.parallel_subsets:
                for hf_subset in self.metadata.eval_langs:  # noqa: PLR1704
                    sent_1, sent_2 = hf_subset.split("-")
                    sentence1.extend(self.dataset[split][sent_1])
                    sentence2.extend(self.dataset[split][sent_2])
            else:
                sent_1, sent_2 = pairs_cols[0]
                for hf_subset in self.metadata.eval_langs:
                    sentence1.extend(self.dataset[hf_subset][split][sent_1])
                    sentence2.extend(self.dataset[hf_subset][split][sent_2])
        else:
            sent_1, sent_2 = pairs_cols[0]
            ds = cast("Dataset", self.dataset[split])
            sentence1 = ds[sent_1]
            sentence2 = ds[sent_2]

        text1_statistics = calculate_text_statistics(sentence1)
        text2_statistics = calculate_text_statistics(sentence2)
        # Not strict: BUCC (superseded by BUCC.v2) filters `sentence1` down to the
        # gold pairs while keeping the full `sentence2` corpus, so the two sides are
        # deliberately ragged and the zip truncates to the shorter one.
        unique_pairs = len(set(zip(sentence1, sentence2, strict=False)))

        return BitextDescriptiveStatistics(
            num_samples=len(sentence1),
            number_of_characters=(
                text1_statistics["total_text_length"]
                + text2_statistics["total_text_length"]
            ),
            unique_pairs=unique_pairs,
            sentence1_statistics=text1_statistics,
            sentence2_statistics=text2_statistics,
        )

    def _push_dataset_to_hub(
        self,
        repo_name: str,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        if self.dataset is None:
            raise ValueError("Dataset is not loaded.")

        if self.fast_loading:
            # AbsTask.fast_load groups the default config by language pair.
            splits: dict[str, list[Dataset]] = defaultdict(list)
            for subset, subset_data in self.dataset.items():
                for split, rows in subset_data.items():
                    splits[str(split)].append(
                        rows.add_column("lang", [subset] * len(rows))
                    )
            merged = DatasetDict(
                {split: concatenate_datasets(parts) for split, parts in splits.items()}
            )
            merged.push_to_hub(repo_name, num_proc=num_proc, **kwargs)
        elif self.metadata.is_multilingual and not self.parallel_subsets:
            self._upload_dataset_to_hub(
                repo_name, list(self._DEFAULT_PAIR[0]), num_proc=num_proc, **kwargs
            )
        elif self.metadata.is_multilingual:
            dataset: dict[str, dict[str, list[str]]] = defaultdict(dict)
            for config in self.metadata.eval_langs:
                logger.info(f"Converting {config} of {self.metadata.name}")

                for split in self.dataset:
                    sent_1, sent_2 = config.split("-")
                    dataset[split][sent_1] = self.dataset[split][sent_1]  # ty: ignore[invalid-assignment]
                    dataset[split][sent_2] = self.dataset[split][sent_2]  # ty: ignore[invalid-assignment]
            dataset_dict = DatasetDict(
                {split: Dataset.from_dict(dataset[split]) for split in dataset}
            )
            dataset_dict.push_to_hub(repo_name, num_proc=num_proc, **kwargs)
        else:
            sentences = DatasetDict()
            for split in self.dataset:
                sent_1, sent_2 = self._get_pairs(self.parallel_subsets)[0]
                sentences[split] = Dataset.from_dict(
                    {
                        "sentence1": self.dataset[split][sent_1],
                        "sentence2": self.dataset[split][sent_2],
                    }
                )
            sentences.push_to_hub(repo_name, num_proc=num_proc, **kwargs)
