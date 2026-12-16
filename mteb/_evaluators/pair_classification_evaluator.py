from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from sklearn.metrics.pairwise import (
    paired_cosine_distances,
    paired_euclidean_distances,
    paired_manhattan_distances,
)

from mteb._create_dataloaders import create_dataloader
from mteb._evaluators.evaluator import Evaluator
from mteb._fast_column import fast_column_to_list
from mteb.similarity_functions import _upcast_low_precision, compute_pairwise_similarity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from datasets import Dataset

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import EncoderProtocol
    from mteb.timing import TimingStack
    from mteb.types import EncodeKwargs, PromptType

logger = logging.getLogger(__name__)


class PairClassificationDistances(TypedDict):
    """Pair classification distances.

    Attributes:
        cosine_scores: Cosine similarity scores.
        euclidean_distances: Euclidean similarity scores.
        manhattan_distances: Manhattan similarity scores.
        similarity_scores: Similarity scores.
        dot_scores: Dot similarity scores.
    """

    cosine_scores: list[float]
    euclidean_distances: list[float]
    manhattan_distances: list[float]
    similarity_scores: list[float]
    dot_scores: list[float]


class PairClassificationEvaluator(Evaluator):
    """Evaluate a model based on the similarity of the embeddings by calculating the accuracy of identifying similar and dissimilar sentences.

    The metrics are the cosine similarity as well as euclidean and Manhattan distance
    The returned score is the accuracy with a specified metric.
    The results are written in a CSV. If a CSV already exists, then values are appended.
    The labels need to be 0 for dissimilar pairs and 1 for similar pairs.

    Args:
        dataset: Dataset to evaluate.
        input1_column_name: The first column of sentences
        input2_column_name: The second column of sentences
        labels: labels[i] is the label for the pair (sentences1[i], sentences2[i]). Must be 0 or 1
        batch_size: Batch size used to compute embeddings
        timer: A context manager that tracks the timing of evaluation phases.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        input1_column_name: str | Mapping[str, str],
        input2_column_name: str | Mapping[str, str],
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
        self.input1_column_name = input1_column_name
        self.input2_column_name = input2_column_name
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
        texts = fast_column_to_list(dataset, "text")
        first_rows: dict[str, int] = {}
        for row, text in enumerate(texts):
            first_rows.setdefault(text, row)
        if len(first_rows) == len(texts):
            return dataset, None
        positions = {text: i for i, text in enumerate(first_rows)}
        return dataset.select(list(first_rows.values())), [
            positions[text] for text in texts
        ]

    def __call__(  # noqa: PLR0914
        self,
        model: EncoderProtocol,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> PairClassificationDistances:
        if isinstance(self.input1_column_name, str):
            cols1: str | list[str] = self.input1_column_name
            ds1_col_names: Mapping[str, str] = {
                self.input1_column_name: self.task_metadata.modalities[0]
            }
        else:
            cols1 = list(self.input1_column_name)
            ds1_col_names = self.input1_column_name

        with self.timer(
            "Encoding samples 1",
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Running pair classification - Encoding samples (1/2)",
        ):
            dataset1, inverse1 = self._select_unique_texts(
                self.dataset.select_columns(cols1).rename_columns(ds1_col_names),
                self.input1_column_name,
            )
            embeddings1 = model.encode(
                create_dataloader(
                    dataset1,
                    task_metadata=self.task_metadata,
                    input_column=self.task_metadata.modalities[0]
                    if (
                        isinstance(self.input1_column_name, str)
                        and len(self.task_metadata.modalities) == 1
                    )
                    else None,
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
        if isinstance(self.input2_column_name, str):
            cols2: str | list[str] = self.input2_column_name
            ds2_col_names: Mapping[str, str] = {
                self.input2_column_name: self.task_metadata.modalities[0]
            }
        else:
            cols2 = list(self.input2_column_name)
            ds2_col_names = self.input2_column_name

        with self.timer(
            "Encoding samples 2",
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Running pair classification - Encoding samples (2/2)",
        ):
            dataset2, inverse2 = self._select_unique_texts(
                self.dataset.select_columns(cols2).rename_columns(ds2_col_names),
                self.input2_column_name,
            )
            embeddings2 = model.encode(
                create_dataloader(
                    dataset2,
                    task_metadata=self.task_metadata,
                    input_column=self.task_metadata.modalities[0]
                    if (
                        isinstance(self.input2_column_name, str)
                        and len(self.task_metadata.modalities) == 1
                    )
                    else None,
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
            log_message="Running pair classification - Evaluating pair similarity...",
        ):
            embeddings1_np = np.asarray(_upcast_low_precision(embeddings1))
            embeddings2_np = np.asarray(_upcast_low_precision(embeddings2))
            cosine_scores = 1 - paired_cosine_distances(embeddings1_np, embeddings2_np)
            manhattan_distances = paired_manhattan_distances(
                embeddings1_np, embeddings2_np
            )
            euclidean_distances = paired_euclidean_distances(
                embeddings1_np, embeddings2_np
            )

            similarity_scores = compute_pairwise_similarity(
                model, embeddings1, embeddings2
            )

            dot_dtype = np.result_type(embeddings1_np, embeddings2_np, np.float32)
            dot_scores = np.asarray(
                [
                    np.dot(left, right)
                    for left, right in zip(
                        embeddings1_np.astype(dot_dtype, copy=False),
                        embeddings2_np.astype(dot_dtype, copy=False),
                        strict=True,
                    )
                ]
            )
        return PairClassificationDistances(
            cosine_scores=cosine_scores.tolist(),
            euclidean_distances=euclidean_distances.tolist(),
            manhattan_distances=manhattan_distances.tolist(),
            similarity_scores=similarity_scores.tolist(),
            dot_scores=dot_scores.tolist(),
        )
