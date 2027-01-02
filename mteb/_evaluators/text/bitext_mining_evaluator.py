from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from datasets import Dataset
from tqdm.auto import tqdm

from mteb._create_dataloaders import create_dataloader
from mteb._evaluators.evaluator import Evaluator
from mteb._ranking import check_scores
from mteb.models.model_meta import ScoringFunction

if TYPE_CHECKING:
    import torch

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import EncoderProtocol
    from mteb.timing import TimingStack
    from mteb.types import Array, EncodeKwargs

logger = logging.getLogger(__name__)


class _ReciprocalPairScorer:
    """Scores (key1, key2) pairs, reusing sim(A, B) as sim(B, A).T for the reverse pair.

    Only valid for symmetric similarity functions, so this is checked once at
    runtime and disabled if it doesn't hold.
    """

    MAX_CACHED_ELEMENTS = (
        20_000_000  # cap on the total size of matrices kept pending a reverse pair
    )

    def __init__(self, model: EncoderProtocol) -> None:
        self.model = model
        self._cache: dict[frozenset[str], tuple[str, torch.Tensor]] = {}
        self._cached_elements = 0  # sum of n_elements over everything in `_cache`
        self._reuse_transpose: bool | None = None

    def score(
        self, key1: str, key2: str, embeddings: dict[str, Array]
    ) -> list[dict[str, float]]:
        cache_key = frozenset((key1, key2))
        cached = self._cache.pop(cache_key, None)
        if cached is not None:
            cached_key1, matrix = cached
            self._cached_elements -= matrix.numel()
            return _top1_from_matrix(matrix if cached_key1 == key1 else matrix.T)

        query_embeddings, corpus_embeddings = embeddings[key1], embeddings[key2]
        n_elements = len(query_embeddings) * len(corpus_embeddings)
        # Cap total pending size, not just this matrix: pairs grouped by first
        # language can queue up many forward matrices before their reverse.
        if (
            self._reuse_transpose is False
            or self._cached_elements + n_elements > self.MAX_CACHED_ELEMENTS
        ):
            return BitextMiningEvaluator._similarity_search(
                query_embeddings, corpus_embeddings, self.model
            )

        import torch

        matrix = torch.as_tensor(
            self.model.similarity(query_embeddings, corpus_embeddings)
        )
        if self._reuse_transpose is None:
            # MaxSim sums over query tokens. A symmetric first pair does not
            # imply that later pairs with different token counts are symmetric.
            meta = getattr(self.model, "mteb_model_meta", None)
            if getattr(meta, "similarity_fn_name", None) is ScoringFunction.MAX_SIM:
                return _top1_from_matrix(matrix)
            self._reuse_transpose = self._check_transpose_safe(
                matrix, query_embeddings, corpus_embeddings
            )
        if self._reuse_transpose:
            self._cache[cache_key] = (key1, matrix)
            self._cached_elements += n_elements
        return _top1_from_matrix(matrix)

    def _check_transpose_safe(
        self, matrix: torch.Tensor, query_embeddings: Array, corpus_embeddings: Array
    ) -> bool:
        import torch

        reverse_matrix = torch.as_tensor(
            self.model.similarity(corpus_embeddings, query_embeddings)
        )
        # Close scores can still select different translations near a tie.
        safe = torch.equal(matrix, reverse_matrix.T) or (
            torch.allclose(matrix, reverse_matrix.T, atol=1e-4, rtol=1e-4)
            and torch.equal(matrix.argmax(dim=0), reverse_matrix.argmax(dim=1))
        )
        logger.info(
            "BitextMiningEvaluator: reusing the transposed similarity matrix for "
            f"reverse-direction pairs is {'enabled' if safe else 'disabled (asymmetric similarity detected)'} "
            "for this model."
        )
        return safe


def _top1_from_matrix(matrix: torch.Tensor) -> list[dict[str, float]]:
    scores, idx = matrix.max(dim=1)
    check_scores(scores)
    scores_list = scores.detach().cpu().tolist()
    idx_list = idx.detach().cpu().tolist()
    return [
        {"corpus_id": corpus_id, "score": score}
        for corpus_id, score in zip(idx_list, scores_list, strict=True)
    ]


class BitextMiningEvaluator(Evaluator):
    def __init__(
        self,
        sentences: Dataset,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        pair_columns: list[tuple[str, str]],
        timer: TimingStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.pairs = pair_columns
        self.n = len(sentences)
        self.sentences = sentences
        self.hf_split = hf_split
        self.hf_subset = hf_subset
        self.task_metadata = task_metadata
        self.timer = timer

    def __call__(
        self,
        model: EncoderProtocol,
        *,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> dict[str, list[dict[str, float]]]:
        pair_elements = {p for pair in self.pairs for p in pair}
        if isinstance(self.sentences, Dataset):
            subsets = [col for col in self.sentences.features if col in pair_elements]
        else:
            # BUCC outputs a dict instead of a Dataset
            subsets = list(pair_elements)

        embeddings = {}
        for sub in tqdm(subsets):
            sentences = (
                self.sentences
                if isinstance(self.sentences, Dataset)
                else Dataset.from_dict({sub: self.sentences[sub]})
            )
            dataloader = create_dataloader(
                sentences,
                task_metadata=self.task_metadata,
                input_column=sub,
                num_proc=num_proc,
                **encode_kwargs,
            )
            with self.timer("Encoding", split=self.hf_split, subset=self.hf_subset):
                embeddings[sub] = model.encode(
                    dataloader,
                    task_metadata=self.task_metadata,
                    # parallel datasets have lang pairs for subset
                    hf_subset=self.hf_subset if self.hf_subset != "parallel" else sub,
                    hf_split=self.hf_split,
                    **encode_kwargs,
                )

        neighbours = {}
        with self.timer(
            "Scoring",
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Finding nearest neighbors...",
        ):
            # No reverse direction to reuse with a single pair.
            if len(self.pairs) <= 1:
                for key1, key2 in self.pairs:
                    neighbours[f"{key1}-{key2}"] = self._similarity_search(
                        embeddings[key1], embeddings[key2], model
                    )
            else:
                scorer = _ReciprocalPairScorer(model)
                for key1, key2 in tqdm(self.pairs, desc="Matching sentences"):
                    neighbours[f"{key1}-{key2}"] = scorer.score(key1, key2, embeddings)
        return neighbours

    @staticmethod
    def _similarity_search(
        query_embeddings: Array,
        corpus_embeddings: Array,
        model: EncoderProtocol,
        query_chunk_size: int = 16384,
        corpus_chunk_size: int = 500_000,
    ) -> list[dict[str, float]]:
        """Finds the top-1 match per query, chunked over queries and corpus.

        Args:
            query_embeddings: A 2 dimensional tensor with the query embeddings.
            corpus_embeddings: A 2 dimensional tensor with the corpus embeddings.
            model: The model used to encode the queries and corpus. This is used to check if the embeddings are on the same device and to encode the
                queries and corpus if they are not already tensors.
            query_chunk_size: Process this many queries simultaneously. Increasing that value increases the speed, but requires more memory.
            corpus_chunk_size: Scans the corpus this many entries at a time. Increasing that value increases the speed, but requires more memory.

        Returns:
            Returns a list with one entry for each query: a dictionary with the keys 'corpus_id' and 'score' of the best (top-1) match.
        """
        import torch

        if len(query_embeddings.shape) == 1:
            query_embeddings = query_embeddings.reshape(1, *query_embeddings.shape)
        if len(corpus_embeddings.shape) == 1:
            corpus_embeddings = corpus_embeddings.reshape(1, *corpus_embeddings.shape)

        # Check that corpus and queries are on the same device
        if (
            isinstance(corpus_embeddings, torch.Tensor)
            and isinstance(query_embeddings, torch.Tensor)
            and corpus_embeddings.device != query_embeddings.device
        ):
            query_embeddings = query_embeddings.to(corpus_embeddings.device)

        n_queries = len(query_embeddings)
        result_queries_list: list[dict[str, float]] = [{} for _ in range(n_queries)]

        for query_start_idx in range(0, n_queries, query_chunk_size):
            query_chunk = query_embeddings[
                query_start_idx : query_start_idx + query_chunk_size
            ]
            best_scores: torch.Tensor | None = None
            best_idx: torch.Tensor | None = None
            # Iterate over chunks of the corpus, keeping a running top-1 across chunks
            for corpus_start_idx in range(0, len(corpus_embeddings), corpus_chunk_size):
                corpus_chunk = corpus_embeddings[
                    corpus_start_idx : corpus_start_idx + corpus_chunk_size
                ]
                similarity_scores = torch.as_tensor(
                    model.similarity(query_chunk, corpus_chunk)
                )
                chunk_scores, chunk_idx = similarity_scores.max(dim=1)
                chunk_idx += corpus_start_idx
                check_scores(chunk_scores)
                if best_scores is None:
                    best_scores, best_idx = chunk_scores, chunk_idx
                else:
                    take_new = chunk_scores > best_scores
                    best_scores = torch.where(take_new, chunk_scores, best_scores)
                    best_idx = torch.where(
                        take_new, chunk_idx, cast("torch.Tensor", best_idx)
                    )

            # Guaranteed to be a torch.Tensor since the corpus-chunk loop above always runs at least once.
            best_scores = cast("torch.Tensor", best_scores)
            best_idx = cast("torch.Tensor", best_idx)
            best_scores_list = best_scores.detach().cpu().tolist()
            best_idx_list = best_idx.detach().cpu().tolist()
            for offset, (corpus_id, score) in enumerate(
                zip(best_idx_list, best_scores_list, strict=True)
            ):
                result_queries_list[query_start_idx + offset] = {
                    "corpus_id": corpus_id,
                    "score": score,
                }

        return result_queries_list
