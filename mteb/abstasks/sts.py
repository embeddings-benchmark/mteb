from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, TypedDict, cast

from scipy.stats import pearsonr, spearmanr

from mteb._evaluators import AnySTSEvaluator
from mteb.models import EncoderProtocol
from mteb.types.statistics import AnySTSDescriptiveStatistics

from ._statistics_calculation import (
    calculate_pair_modality_statistics,
    calculate_score_statistics,
)
from ._uncertainty import bootstrap_correlation_uncertainty
from .abstask import AbsTask, _input_column_modalities, _pair_content_columns

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from datasets import Dataset

    from mteb._evaluators.any_sts_evaluator import STSEvaluatorScores
    from mteb.models import MTEBModels
    from mteb.timing import TimingStack
    from mteb.types import EncodeKwargs, Modalities, PromptType

logger = logging.getLogger(__name__)


class STSMetrics(TypedDict):
    """Metrics for STS tasks

    Attributes:
        pearson: Pearson correlation coefficient using the model's similarity function or cosine similarity if not available
        spearman: Spearman correlation coefficient using the model's similarity function or cosine similarity if not available
        cosine_pearson: Pearson correlation coefficient using cosine similarity
        cosine_spearman: Spearman correlation coefficient using cosine similarity
        manhattan_pearson: Pearson correlation coefficient using Manhattan distance
        manhattan_spearman: Spearman correlation coefficient using Manhattan distance
        euclidean_pearson: Pearson correlation coefficient using Euclidean distance
        euclidean_spearman: Spearman correlation coefficient using Euclidean distance
    """

    pearson: float
    spearman: float
    cosine_pearson: float
    cosine_spearman: float
    manhattan_pearson: float
    manhattan_spearman: float
    euclidean_pearson: float
    euclidean_spearman: float


class AbsTaskSTS(AbsTask):
    """The class which semantic textual similarity (STS) tasks inherit from.

    A semantic textual similarity (STS) task consists of a dataset with pairs of sentences and corresponding similarity scores.
    The task is to predict the similarity score for each pair of sentences.

    The task works by encoding the sentences using the provided model and then calculating similarity scores using both the model-defined similarity
    function (if available) and generic similarity functions, including cosine similarity, Manhattan distance, and Euclidean distance.
    The predicted similarity scores are then compared to the true similarity scores using Pearson and Spearman correlation coefficients.


    Attributes:
        dataset: Dataset or dict of Datasets for different subsets (e.g., languages). Dataset must contain columns specified in column_names and a 'score' column.
            Columns in column_names should contain the text or image data to be compared.
        column_names: Tuple containing the names of the two columns to compare.
        min_score: Minimum possible score in the dataset.
        max_score: Maximum possible score in the dataset.
        abstask_prompt: Prompt to use for the task for instruction model if not prompt is provided in TaskMetadata.prompt.
        input1_prompt_type: Type of prompt of first input. Used for asymmetric tasks.
        input2_prompt_type: Type of prompt of second input. Used for asymmetric tasks.
    """

    abstask_prompt = "Retrieve semantically similar text."
    column_names: (
        tuple[str, str]
        | tuple[
            Mapping[str, Modalities],
            Mapping[str, Modalities],
        ]
    ) = (
        "sentence1",
        "sentence2",
    )
    min_score: int = 0
    max_score: int = 5
    input1_prompt_type: PromptType | None = None
    input2_prompt_type: PromptType | None = None

    def _get_content_columns(self) -> dict[str, Modalities]:
        return _pair_content_columns(self.column_names, self.modalities)

    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: Dataset,
        *,
        encode_kwargs: EncodeKwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> STSMetrics:
        if not isinstance(model, EncoderProtocol):
            raise TypeError("Expected model to be an instance of EncoderProtocol")

        normalized_scores = list(map(self._normalize, data_split["score"]))

        evaluator = AnySTSEvaluator(
            data_split,
            self.column_names,
            task_metadata=self.metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            input1_prompt_type=self.input1_prompt_type,
            input2_prompt_type=self.input2_prompt_type,
            timer=timer,
            **kwargs,
        )
        scores = evaluator(
            model,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
        )

        if prediction_folder:
            self._save_task_predictions(
                scores,
                model,
                prediction_folder,
                encode_kwargs=encode_kwargs,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )

        return self._calculate_scores(scores, normalized_scores)

    def _calculate_scores(
        self, scores: STSEvaluatorScores, normalized_scores: list[float]
    ) -> STSMetrics:
        def compute_corr(x: list[float], y: list[float]) -> tuple[float, float]:
            """Return (pearson, spearman) correlations between x and y."""
            return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])

        cosine_pearson, cosine_spearman = compute_corr(
            normalized_scores, scores["cosine_scores"]
        )
        manhattan_pearson, manhattan_spearman = compute_corr(
            normalized_scores, scores["manhattan_distances"]
        )
        euclidean_pearson, euclidean_spearman = compute_corr(
            normalized_scores, scores["euclidean_distances"]
        )

        if scores["similarity_scores"] is not None:
            pearson, spearman = compute_corr(
                normalized_scores, scores["similarity_scores"]
            )
        else:
            # if model does not have a similarity function, assume cosine similarity
            pearson, spearman = cosine_pearson, cosine_spearman

        result: dict[str, float] = {
            # using the models own similarity score
            "pearson": pearson,
            "spearman": spearman,
            # generic similarity scores
            "cosine_pearson": cosine_pearson,
            "cosine_spearman": cosine_spearman,
            "manhattan_pearson": manhattan_pearson,
            "manhattan_spearman": manhattan_spearman,
            "euclidean_pearson": euclidean_pearson,
            "euclidean_spearman": euclidean_spearman,
        }
        if self.compute_uncertainty:
            predicted_by_prefix: dict[str, list[float]] = {
                "cosine": scores["cosine_scores"],
                "manhattan": scores["manhattan_distances"],
                "euclidean": scores["euclidean_distances"],
            }
            if scores["similarity_scores"] is not None:
                predicted_by_prefix[""] = scores["similarity_scores"]
            uncertainty = bootstrap_correlation_uncertainty(
                normalized_scores,
                predicted_by_prefix,
                n_bootstrap=self.uncertainty_n_bootstrap,
                confidence_level=self.uncertainty_confidence_level,
                seed=self.seed,
                point_estimates=result,
            )
            if scores["similarity_scores"] is None:
                for corr_name in ("pearson", "spearman"):
                    for suffix in ("_stderr", "_ci_low", "_ci_high"):
                        src_key = f"cosine_{corr_name}{suffix}"
                        if src_key in uncertainty:
                            uncertainty[f"{corr_name}{suffix}"] = uncertainty[src_key]
            result.update(uncertainty)
        return cast("STSMetrics", result)

    def _calculate_descriptive_statistics_from_split(
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
        num_proc: int | None = None,
    ) -> AnySTSDescriptiveStatistics:
        dataset = self.dataset
        if dataset is None:
            raise RuntimeError(
                "Dataset not loaded. To load dataset run `task.load_data()`."
            )

        score: list[float]
        if hf_subset:
            subset_split = dataset[hf_subset][split]
            score = subset_split["score"]
            n = len(score)

            def _load_col(col: str) -> list[Any]:
                return list(subset_split[col])

        elif compute_overall:
            score = []
            for _subset in self.metadata.eval_langs:
                score.extend(dataset[_subset][split]["score"])
            n = len(score)

            def _load_col(col: str) -> list[Any]:
                result: list[Any] = []
                for subset in self.metadata.eval_langs:
                    result.extend(dataset[subset][split][col])
                return result

        else:
            # monolingual tasks store a DatasetDict keyed by split directly
            mono_split = cast("Dataset", dataset[split])
            score = mono_split["score"]
            n = len(score)

            def _load_col(col: str) -> list[Any]:
                return list(mono_split[col])

        modalities = self.metadata.modalities
        pair_stats = calculate_pair_modality_statistics(
            _input_column_modalities(self.column_names[0], modalities),
            _input_column_modalities(self.column_names[1], modalities),
            _load_col,
            n,
            max_workers=num_proc,
            symmetric=True,
        )
        labels_statistics = calculate_score_statistics(score)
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

        return AnySTSDescriptiveStatistics(
            num_samples=n,
            number_of_characters=number_of_characters,
            unique_pairs=pair_stats["unique_pairs"],
            text1_statistics=pair_stats["text1_statistics"],
            text2_statistics=pair_stats["text2_statistics"],
            image1_statistics=pair_stats["image1_statistics"],
            image2_statistics=pair_stats["image2_statistics"],
            audio1_statistics=pair_stats["audio1_statistics"],
            audio2_statistics=pair_stats["audio2_statistics"],
            video1_statistics=pair_stats["video1_statistics"],
            video2_statistics=pair_stats["video2_statistics"],
            label_statistics=labels_statistics,
        )

    def _push_dataset_to_hub(
        self,
        repo_name: str,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        cols = [
            col
            for column in self.column_names
            for col in ([column] if isinstance(column, str) else column)
        ]
        self._upload_dataset_to_hub(
            repo_name,
            [*cols, "score"],
            num_proc=num_proc,
            **kwargs,
        )

    def _normalize(self, x: float) -> float:
        return (x - self.min_score) / (self.max_score - self.min_score)
