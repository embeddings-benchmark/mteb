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
        if self.index is not None and self.index.d != dim:
            raise ValueError(
                f"Expected embeddings of dimension {self.index.d}, got {dim}."
            )

        embeddings_f32 = self._prepare_embeddings(embeddings)
        index = self.index if self.index is not None else self.index_type(dim)
        index.add(embeddings_f32)
        self.index = index
        self.idxs.extend(idxs)
        logger.info(f"FAISS index built with {len(idxs)} vectors of dim {dim}.")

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
            capped_top_k = min(top_k, self.index.ntotal)
            sim_array, id_array = self.index.search(embeddings_f32, capped_top_k)
            similarities = sim_array.tolist()
            ids = id_array.tolist()

        if issubclass(self.index_type, faiss.IndexFlatL2):
            similarities = [
                (-np.sqrt(np.maximum(scores, 0))).tolist() for scores in similarities
            ]

        return similarities, ids

    def _reranking(
        self,
        index: faiss.Index,
        embeddings: Array,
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

            # Search returns scores and indices in one call
            scores, local_indices = sub_reranking_index.search(
                query_emb.reshape(1, -1).astype(np.float32),
                min(top_k, len(candidate_indices)),
            )
            # faiss will output 2d arrays even for single query
            scores_all.append(scores[0].tolist())
            idxs_all.append(local_indices[0].tolist())

        return scores_all, idxs_all

    def clear(self) -> None:
        """Clear all stored documents and embeddings from the backend."""
        self.index = None
        self.idxs = []
