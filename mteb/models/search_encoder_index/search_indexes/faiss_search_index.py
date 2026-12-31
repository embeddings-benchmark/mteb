from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, cast

import numpy as np

from mteb._requires_package import _is_package_available
from mteb.models.model_meta import ScoringFunction

if TYPE_CHECKING:
    from collections.abc import Callable

    import faiss
    from numpy.typing import NDArray

    from mteb.models.models_protocols import EncoderProtocol
    from mteb.types import Array, TopRankedDocumentsType


logger = logging.getLogger(__name__)


class FaissSearchIndex:
    """FAISS-based backend for encoder-based search.

    Supports both full-corpus retrieval and reranking (via `top_ranked`).

    Notes:
        - Stores *all* embeddings in memory (IndexFlatIP or IndexFlatL2).
        - Expects embeddings to be normalized if cosine similarity is desired.
    """

    _normalize: bool = False

    def __init__(self, model: EncoderProtocol) -> None:
        if not _is_package_available("faiss"):
            raise ImportError(
                "FAISS is required for FaissSearchIndex. Please install with `pip install mteb[faiss-cpu]`."
            )

        from faiss import IndexFlatIP, IndexFlatL2

        self.index_type: type[faiss.Index]
        # https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
        if model.mteb_model_meta.similarity_fn_name is ScoringFunction.DOT_PRODUCT:
            self.index_type = IndexFlatIP
        elif model.mteb_model_meta.similarity_fn_name is ScoringFunction.COSINE:
            self.index_type = IndexFlatIP
            self._normalize = True
        elif model.mteb_model_meta.similarity_fn_name is ScoringFunction.EUCLIDEAN:
            self.index_type = IndexFlatL2
        else:
            raise ValueError(
                f"FAISS backend does not support similarity function {model.mteb_model_meta.similarity_fn_name}. "
                f"Available: {ScoringFunction.DOT_PRODUCT}, {ScoringFunction.COSINE}, {ScoringFunction.EUCLIDEAN}."
            )

        self.idxs: list[str] = []
        self.index: faiss.Index | None = None

    def _prepare_embeddings(self, embeddings: Array) -> NDArray[np.float32]:
        import faiss
        import torch

        # FAISS normalizes in place, so keep the caller's embeddings untouched.
        if isinstance(embeddings, torch.Tensor):
            vectors = (
                embeddings.detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
                .numpy()
            )
        else:
            vectors = embeddings.astype(np.float32)
        if self._normalize:
            faiss.normalize_L2(vectors)
        if np.isnan(vectors).any():
            raise ValueError("NaN values detected in the embeddings passed to FAISS")
        return cast("NDArray[np.float32]", vectors)

    def add_documents(self, embeddings: Array, idxs: list[str]) -> None:
        """Add all document embeddings and their IDs to FAISS index."""
        if embeddings.ndim != 2 or embeddings.shape[0] != len(idxs):
            raise ValueError("Expected one embedding row per document ID.")

        dim = embeddings.shape[1]
        index = self.index
        if index is None:
            index = self.index_type(dim)
        elif index.d != dim:
            raise ValueError(f"Expected embeddings of dimension {index.d}, got {dim}.")

        index.add(self._prepare_embeddings(embeddings))
        self.index = index
        self.idxs.extend(idxs)
        logger.info(f"Added {len(idxs)} vectors of dimension {dim} to FAISS.")

    def search(
        self,
        embeddings: Array,
        top_k: int,
        similarity_fn: Callable[[Array, Array], Array],
        top_ranked: TopRankedDocumentsType | None = None,
        query_idx_to_id: dict[int, str] | None = None,
    ) -> tuple[list[list[float]], list[list[int]]]:
        """Search using FAISS."""
        import faiss

        if self.index is None:
            raise ValueError("No index built. Call add_document() first.")

        embeddings_f32 = self._prepare_embeddings(embeddings)
        if top_ranked is not None:
            if query_idx_to_id is None:
                raise ValueError("query_idx_to_id must be provided when reranking.")

            similarities, ids = self._reranking(
                self.index,
                embeddings_f32,
                top_k,
                top_ranked=top_ranked,
                query_idx_to_id=query_idx_to_id,
            )
        else:
            sim_array, id_array = self._search(
                self.index, embeddings_f32, top_k, self.idxs
            )
            similarities = sim_array.tolist()
            ids = id_array.tolist()

        if issubclass(self.index_type, faiss.IndexFlatL2):
            similarities = [
                (-np.sqrt(np.maximum(scores, 0))).tolist() for scores in similarities
            ]

        return similarities, ids

    @staticmethod
    def _search(
        index: faiss.Index,
        queries: NDArray[np.float32],
        top_k: int,
        doc_ids: list[str],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Break ties at the cutoff using IDs in this index's row order."""
        import faiss

        scores, rows = index.search(queries, min(top_k + 1, index.ntotal))
        if top_k == 0 or top_k >= index.ntotal:
            return scores[:, :top_k], rows[:, :top_k]

        tied = np.flatnonzero(scores[:, top_k - 1] == scores[:, top_k])
        batched = queries.size >= faiss.cvar.distance_compute_blas_threshold
        # FAISS has a specialized BLAS L2 top-1 kernel with different rounding.
        if batched and top_k == 1 and index.metric_type == faiss.METRIC_L2:
            best_scores, best_rows = index.search(queries, 1)
        else:
            best_scores, best_rows = scores[:, :top_k], rows[:, :top_k]
        if tied.size:
            # Keep the batch shape for BLAS: rescoring a single query can
            # change which scores are exactly tied.
            batch = queries if batched else queries[tied]
            query_rows = tied.tolist() if batched else range(len(tied))
            cutoffs = dict(zip(query_rows, scores[tied, top_k], strict=True))
            candidates = FaissSearchIndex._cutoff_rows(
                index, batch, cutoffs, doc_ids, top_k
            )
            for q, matches in zip(tied, candidates, strict=True):
                count = int(np.count_nonzero(scores[q, :top_k] == scores[q, top_k]))
                best_rows[q, top_k - count :] = matches[:count]
        return best_scores, best_rows

    @staticmethod
    def _cutoff_rows(
        index: faiss.Index,
        queries: NDArray[np.float32],
        cutoffs: dict[int, np.float32],
        doc_ids: list[str],
        top_k: int,
    ) -> list[list[int]]:
        """Scan FAISS database blocks to bound memory even when all scores tie."""
        import faiss

        # FAISS uses a strict radius, so include the cutoff by one float32 step.
        if index.metric_type == faiss.METRIC_L2:
            radius = np.nextafter(max(cutoffs.values()), np.float32(np.inf))
        else:
            radius = np.nextafter(min(cutoffs.values()), np.float32(-np.inf))
        best: dict[int, list[int]] = {q: [] for q in cutoffs}
        block_size = faiss.cvar.distance_compute_blas_database_bs
        for start in range(0, index.ntotal, block_size):
            block = type(index)(index.d)
            block.add(index.reconstruct_n(start, min(block_size, index.ntotal - start)))
            limits, values, indices = block.range_search(queries, float(radius))
            for q, cutoff in cutoffs.items():
                span = slice(limits[q], limits[q + 1])
                matches = indices[span][values[span] == cutoff]
                best[q].extend((start + matches).tolist())
                best[q].sort(key=doc_ids.__getitem__, reverse=True)
                del best[q][top_k:]
        return list(best.values())

    def _reranking(
        self,
        index: faiss.Index,
        embeddings: NDArray[np.float32],
        top_k: int,
        top_ranked: TopRankedDocumentsType,
        query_idx_to_id: dict[int, str],
    ) -> tuple[list[list[float]], list[list[int]]]:
        doc_id_to_idx = {doc_id: i for i, doc_id in enumerate(self.idxs)}
        scores_all: list[list[float]] = []
        idxs_all: list[list[int]] = []

        for query_idx, query_emb in enumerate(embeddings):
            query_id = query_idx_to_id[query_idx]
            ranked_ids = top_ranked.get(query_id)
            if not ranked_ids:
                msg = f"No top-ranked documents for query {query_id}"
                logger.warning(msg)
                warnings.warn(msg, stacklevel=2)
                scores_all.append([])
                idxs_all.append([])
                continue

            candidate_indices = [doc_id_to_idx[doc_id] for doc_id in ranked_ids]
            candidate_embs = np.vstack(
                [index.reconstruct(idx) for idx in candidate_indices]
            )
            sub_reranking_index = self.index_type(index.d)
            sub_reranking_index.add(candidate_embs)

            scores, local_indices = self._search(
                sub_reranking_index, query_emb.reshape(1, -1), top_k, ranked_ids
            )
            # faiss will output 2d arrays even for single query
            scores_all.append(scores[0].tolist())
            idxs_all.append(local_indices[0].tolist())

        return scores_all, idxs_all

    def clear(self) -> None:
        """Clear all stored documents and embeddings from the backend."""
        self.index = None
        self.idxs = []
