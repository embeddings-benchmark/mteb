from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from datasets import Dataset
from tqdm.auto import tqdm

from mteb._create_dataloaders import _create_dataloader_from_texts
from mteb._evaluators.evaluator import Evaluator

if TYPE_CHECKING:
    import torch

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import EncoderProtocol
    from mteb.timing import TimingStack
    from mteb.types import Array, EncodeKwargs

logger = logging.getLogger(__name__)


class _ReciprocalPairScorer:
    """Scores (key1, key2) language pairs, reusing work across reverse pairs.

    Every unordered pair of keys is typically scored in both directions (e.g.
    eng-fra and fra-eng), and sim(B, A) is just sim(A, B).T for an ordinary
    (symmetric) similarity function. Reusing the transposed matrix for the
    reverse direction roughly halves the similarity-search cost for tasks with
    many language pairs.

    This is only correct for similarity functions where
    sim(A, B) == sim(B, A).T, which does not generally hold for asymmetric
    scoring (e.g. some multi-vector/late-interaction models), so it is
    verified once at runtime before being relied on, and silently disabled
    (falling back to the always-correct per-pair computation) if that check
    fails.
    """

    # Only cache matrices small enough that keeping a few of them around
    # (while waiting for their reverse pair to show up) is not a problem.
    MAX_CACHED_ELEMENTS = 20_000_000

    def __init__(self, model: EncoderProtocol) -> None:
        self.model = model
        self._cache: dict[frozenset[str], tuple[str, torch.Tensor]] = {}
        self._reuse_transpose: bool | None = None

    def score(
        self, key1: str, key2: str, embeddings: dict[str, Array]
    ) -> list[dict[str, float]]:
        cache_key = frozenset((key1, key2))
        cached = self._cache.pop(cache_key, None)
        if cached is not None:
            cached_key1, matrix = cached
            return _top1_from_matrix(matrix if cached_key1 == key1 else matrix.T)

        query_embeddings, corpus_embeddings = embeddings[key1], embeddings[key2]
        n_elements = len(query_embeddings) * len(corpus_embeddings)
        if self._reuse_transpose is False or n_elements > self.MAX_CACHED_ELEMENTS:
            return BitextMiningEvaluator._similarity_search(
                query_embeddings, corpus_embeddings, self.model
            )

        import torch

        matrix = torch.as_tensor(self.model.similarity(query_embeddings, corpus_embeddings))
        if self._reuse_transpose is None:
            self._reuse_transpose = self._check_transpose_safe(
                matrix, query_embeddings, corpus_embeddings
            )
        if self._reuse_transpose:
            self._cache[cache_key] = (key1, matrix)
        return _top1_from_matrix(matrix)

    def _check_transpose_safe(
        self, matrix: torch.Tensor, query_embeddings: Array, corpus_embeddings: Array
    ) -> bool:
        import torch

        reverse_matrix = torch.as_tensor(
            self.model.similarity(corpus_embeddings, query_embeddings)
        )
        safe = bool(torch.allclose(matrix, reverse_matrix.T, atol=1e-4, rtol=1e-4))
        logger.info(
            "BitextMiningEvaluator: reusing the transposed similarity matrix for "
            f"reverse-direction pairs is {'enabled' if safe else 'disabled (asymmetric similarity detected)'} "
            "for this model."
        )
        return safe


def _top1_from_matrix(matrix: torch.Tensor) -> list[dict[str, float]]:
    scores, idx = matrix.max(dim=1)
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
            dataloader = _create_dataloader_from_texts(
                self.sentences[sub],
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
            # With a single pair there is no reverse direction to ever reuse,
            # so skip the scorer's cache/symmetry-check bookkeeping entirely.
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
        """This function performs a cosine similarity search between a list of query embeddings and a list of corpus embeddings.

        It can be used for Information Retrieval / Semantic Search for corpora up to about 1 Million entries.

        Only the single best (top-1) match per query is kept, computed with vectorized
        tensor ops (one chunked similarity matrix plus a running ``max``/``where`` merge)
        instead of a per-query Python loop and a ``sorted()`` call for every query in every
        chunk, which otherwise dominates runtime for tasks with many query/corpus pairs
        (e.g. BitextMining tasks with hundreds of language pairs).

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
            best_scores = None
            best_idx = None
            # Iterate over chunks of the corpus, keeping a running top-1 across chunks
            for corpus_start_idx in range(0, len(corpus_embeddings), corpus_chunk_size):
                corpus_chunk = corpus_embeddings[
                    corpus_start_idx : corpus_start_idx + corpus_chunk_size
                ]
                similarity_scores = torch.as_tensor(
                    model.similarity(query_chunk, corpus_chunk)
                )
                chunk_scores, chunk_idx = similarity_scores.max(dim=1)
                chunk_idx = chunk_idx + corpus_start_idx
                if best_scores is None:
                    best_scores, best_idx = chunk_scores, chunk_idx
                else:
                    take_new = chunk_scores > best_scores
                    best_scores = torch.where(take_new, chunk_scores, best_scores)
                    best_idx = torch.where(take_new, chunk_idx, best_idx)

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
