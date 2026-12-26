from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from mteb.models.search_wrappers import _top_k_documents

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any, Protocol

    from numpy.typing import NDArray

    from mteb.types import Array, TopRankedDocumentsType

    class _MuveraEncoder(Protocol):
        def process_document(self, vectors: NDArray[np.float32]) -> NDArray[Any]: ...

        def process_query(self, vectors: NDArray[np.float32]) -> NDArray[Any]: ...


def _tokens(embedding: Array) -> NDArray[np.float32]:
    if embedding.ndim != 2 or not len(embedding):
        raise ValueError("Expected a nonempty (tokens, dimensions) matrix per input.")
    if isinstance(embedding, np.ndarray):
        return embedding.astype(np.float32, copy=False)
    return embedding.detach().cpu().float().numpy()


class MuveraSearchIndex:
    """Shortlist multi-vector documents with [MUVERA](https://arxiv.org/abs/2405.19504), then rerank with MaxSim.

    The index retains the original token matrices for exact scoring. Only the
    shortlist is approximate. Search is exhaustive when the shortlist covers
    all eligible documents.
    """

    def __init__(self, encoder: _MuveraEncoder, *, num_candidates: int = 100) -> None:
        """Create an in-memory index.

        Args:
            encoder: A configured FastEmbed Muvera instance shared by documents and queries.
            num_candidates: Number of documents to rerank, raised to at least the requested top_k.
        """
        if num_candidates < 1:
            raise ValueError("num_candidates must be positive.")
        self.encoder = encoder
        self.num_candidates = num_candidates
        self._documents: list[Array] = []
        self._ids: list[str] = []
        self._positions: dict[str, int] = {}
        self._blocks: list[NDArray[np.float32]] = []

    def add_documents(
        self, embeddings: Array | Sequence[Array], idxs: list[str]
    ) -> None:
        """Append one variable-length token matrix per document ID."""
        if len(embeddings) != len(idxs):
            raise ValueError("Expected one ID per document.")
        if not idxs:
            return
        if len(set(idxs)) != len(idxs) or any(x in self._positions for x in idxs):
            raise ValueError("Document IDs must be unique.")
        documents = [
            d if isinstance(d, np.ndarray) else d.detach().cpu() for d in embeddings
        ]
        block = np.asarray(
            [self.encoder.process_document(_tokens(d)) for d in documents],
            dtype=np.float32,
        )
        self._blocks.append(block)
        self._positions.update(
            (doc_id, i) for i, doc_id in enumerate(idxs, len(self._ids))
        )
        self._ids.extend(idxs)
        self._documents.extend(documents)

    def search(
        self,
        embeddings: Array | Sequence[Array],
        top_k: int,
        similarity_fn: Callable[[Array, Array], Array],
        top_ranked: TopRankedDocumentsType | None = None,
        query_idx_to_id: dict[int, str] | None = None,
    ) -> tuple[list[list[float]], list[list[int]]]:
        """Return MaxSim scores and positions in the corpus or each query's candidate list."""
        import torch

        if top_k < 0:
            raise ValueError("top_k must be nonnegative.")
        if not self._blocks:
            raise ValueError("No index built. Call add_documents first.")
        # Amortize repeated additions without copying the entire index per batch.
        if len(self._blocks) > 1:
            self._blocks = [np.concatenate(self._blocks)]
        index = self._blocks[0]
        limit = max(top_k, self.num_candidates)
        values: list[list[float]] = []
        indices: list[list[int]] = []
        for i, query in enumerate(embeddings):
            ids = self._ids
            if top_ranked is not None:
                if query_idx_to_id is None:
                    raise ValueError("query_idx_to_id must be provided when reranking.")
                ids = top_ranked.get(query_idx_to_id[i], [])
            if not ids or top_k == 0:
                values.append([])
                indices.append([])
                continue

            if len(ids) > limit:
                vectors = (
                    index
                    if top_ranked is None
                    else index[[self._positions[x] for x in ids]]
                )
                sketch = self.encoder.process_query(_tokens(query)).astype(
                    np.float32, copy=False
                )
                _, selected = _top_k_documents(
                    torch.from_numpy(vectors @ sketch)[None, :], ids, limit
                )
                shortlist = selected[0]
            else:
                shortlist = list(range(len(ids)))

            candidates = [ids[j] for j in shortlist]
            documents = [self._documents[self._positions[x]] for x in candidates]
            scores = torch.as_tensor(
                similarity_fn(cast("Array", [query]), cast("Array", documents))
            )
            scores_top, order = _top_k_documents(scores, candidates, top_k)
            values.append(scores_top[0])
            indices.append([shortlist[j] for j in order[0]])
        return values, indices

    def clear(self) -> None:
        """Discard all document vectors, encodings and ID mappings."""
        self._documents.clear()
        self._ids.clear()
        self._positions.clear()
        self._blocks.clear()
