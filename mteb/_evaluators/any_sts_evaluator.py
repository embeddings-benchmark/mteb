from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, TypedDict, cast

from sklearn.metrics.pairwise import (
    paired_cosine_distances,
    paired_euclidean_distances,
    paired_manhattan_distances,
)

from mteb._create_dataloaders import _unique_text_rows, create_dataloader
from mteb.similarity_functions import _to_numpy_compatible, compute_pairwise_similarity

from .evaluator import Evaluator

if TYPE_CHECKING:
    from collections.abc import Mapping

    from datasets import Dataset

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import EncoderProtocol
    from mteb.timing import TimingStack
    from mteb.types import EncodeKwargs, PromptType

logger = logging.getLogger(__name__)


class STSEvaluatorScores(TypedDict):
    """Scores for STS evaluation

    Attributes:
        cosine_scores: Cosine similarity scores between pairs of sentences.
        manhattan_distances: Negative Manhattan distances between pairs of sentences.
        euclidean_distances: Negative Euclidean distances between pairs of sentences.
        similarity_scores: Similarity scores computed using the model's similarity function, if available.
    """

    cosine_scores: list[float]
    manhattan_distances: list[float]
    euclidean_distances: list[float]
    similarity_scores: list[float] | None


class AnySTSEvaluator(Evaluator):
    def __init__(
        self,
        dataset: Dataset,
        sentences_column_names: (
            tuple[str, str] | tuple[Mapping[str, str], Mapping[str, str]]
        ),
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        input1_prompt_type: PromptType | None,
        input2_prompt_type: PromptType | None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.dataset = dataset
        self.input_columns = sentences_column_names
        self.task_metadata = task_metadata
        self.hf_split = hf_split
        self.hf_subset = hf_subset
        self.input1_prompt_type = input1_prompt_type
        self.input2_prompt_type = input2_prompt_type
        self.timer = timer

    def _select_unique_texts(
        self, dataset: Dataset, column_name: str | Mapping[str, str]
    ) -> tuple[Dataset, list[int] | None]:
        """Keep the first row of each distinct text, so that each text is encoded once.

        Each column is deduplicated on its own because the columns can have different prompt types.

        Returns:
            The reduced dataset and each row's position in it, or `dataset` and `None` if the column
            is not a single text column or has no repeated text.
        """
        modalities = self.task_metadata.modalities
        if not isinstance(column_name, str) or modalities != ["text"]:
            return dataset, None
        first_rows, positions = _unique_text_rows(dataset)
        if len(first_rows) == len(positions):
            return dataset, None
        return dataset.select(first_rows), positions

    def __call__(  # noqa: PLR0914
        self,
        model: EncoderProtocol,
        *,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> STSEvaluatorScores:
        if (
            isinstance(self.input_columns[0], str)
            and len(self.task_metadata.modalities) == 1
        ):
            cols1: str | list[str] = self.input_columns[0]
            ds1_col_names: Mapping[str, str] = {
                self.input_columns[0]: self.task_metadata.modalities[0]
            }
        else:
            input1 = cast("Mapping[str, str]", self.input_columns[0])
            cols1 = list(input1)
            ds1_col_names = input1

        with self.timer(
            "Encoding samples 1",
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Running semantic similarity - Encoding samples (1/2)",
        ):
            dataset1, inverse1 = self._select_unique_texts(
                self.dataset.select_columns(cols1).rename_columns(ds1_col_names),
                self.input_columns[0],
            )
            embeddings1 = model.encode(
                create_dataloader(
                    dataset1,
                    task_metadata=self.task_metadata,
                    num_proc=num_proc,
                    **encode_kwargs,
                ),
                task_metadata=self.task_metadata,
                hf_split=self.hf_split,
                hf_subset=self.hf_subset,
                prompt_type=self.input1_prompt_type,
                **encode_kwargs,
            )
            if inverse1 is not None:
                embeddings1 = embeddings1[inverse1]

        if (
            isinstance(self.input_columns[1], str)
            and len(self.task_metadata.modalities) == 1
        ):
            cols2: str | list[str] = self.input_columns[1]
            ds2_col_names: Mapping[str, str] = {
                self.input_columns[1]: self.task_metadata.modalities[0]
            }
        else:
            input2 = cast("Mapping[str, str]", self.input_columns[1])
            cols2 = list(input2)
            ds2_col_names = input2

        with self.timer(
            "Encoding samples 2",
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Running semantic similarity - Encoding samples (2/2)...",
        ):
            dataset2, inverse2 = self._select_unique_texts(
                self.dataset.select_columns(cols2).rename_columns(ds2_col_names),
                self.input_columns[1],
            )
            embeddings2 = model.encode(
                create_dataloader(
                    dataset2,
                    task_metadata=self.task_metadata,
                    num_proc=num_proc,
                    **encode_kwargs,
                ),
                task_metadata=self.task_metadata,
                hf_split=self.hf_split,
                hf_subset=self.hf_subset,
                prompt_type=self.input2_prompt_type,
                **encode_kwargs,
            )
            if inverse2 is not None:
                embeddings2 = embeddings2[inverse2]

        with self.timer(
            "Scoring",
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Running semantic similarity - Evaluating similarity...",
        ):
            embeddings1_np = _to_numpy_compatible(embeddings1)
            embeddings2_np = _to_numpy_compatible(embeddings2)
            cosine_scores = 1 - (
                paired_cosine_distances(embeddings1_np, embeddings2_np)
            )
            manhattan_distances = -paired_manhattan_distances(
                embeddings1_np, embeddings2_np
            )
            euclidean_distances = -paired_euclidean_distances(
                embeddings1_np, embeddings2_np
            )
            similarity_scores = compute_pairwise_similarity(
                model, embeddings1, embeddings2
            )

        logger.info("Running semantic similarity - Finished.")
        return STSEvaluatorScores(
            cosine_scores=cosine_scores.tolist(),
            manhattan_distances=manhattan_distances.tolist(),
            euclidean_distances=euclidean_distances.tolist(),
            similarity_scores=similarity_scores.tolist(),
        )
