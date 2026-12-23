from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from mteb.models.cache_wrappers.cache_backends._ragged_storage import (
    _RaggedCacheBase,
)

if TYPE_CHECKING:
    from pathlib import Path

    import torch
    from numpy.typing import NDArray

    from mteb.types import Array

_ENTRY_DTYPE = np.dtype([("index", np.int32), ("value", np.float32)])


class SparseCache(_RaggedCacheBase):
    """Cache for sparse embeddings (e.g. SPLADE), storing only the non-zero entries of each vector.

    Vectors added as sparse torch tensors are returned as 1D sparse COO tensors; dense vectors
    (as sparse encoders return for tasks that need dense embeddings) are returned as dense arrays.
    """

    _storage_file_name = "entries.npy"
    _dtype = _ENTRY_DTYPE

    def __init__(self, directory: str | Path, initial_rows: int = 100_000) -> None:
        super().__init__(directory, initial_rows=initial_rows)
        self.is_sparse: bool | None = None

    def _metadata(self) -> dict[str, Any]:
        return {**super()._metadata(), "is_sparse": self.is_sparse}

    def _load_metadata(self, metadata: dict[str, Any]) -> None:
        super()._load_metadata(metadata)
        self.is_sparse = metadata["is_sparse"]

    @staticmethod
    def _nonzero_entries(
        vectors: Array, positions: list[int]
    ) -> tuple[NDArray[np.void], NDArray[np.intp]]:
        """Return the non-zero `(index, value)` entries of the requested rows, and their count per row."""
        import torch

        if isinstance(vectors, torch.Tensor) and vectors.is_sparse:
            coalesced = vectors.detach().cpu().coalesce()
            coordinates = coalesced.indices().numpy()
            all_values = coalesced.values().float().numpy()
            # Coalesced entries are sorted by row, so each row is a contiguous slice
            bounds = np.searchsorted(coordinates[0], np.arange(len(vectors) + 1))
            starts = bounds[positions]
            lengths = bounds[np.asarray(positions) + 1] - starts
            # Offset of each selected entry within its row, added to the row's start
            offsets = np.arange(lengths.sum()) - np.repeat(
                np.cumsum(lengths) - lengths, lengths
            )
            selected = np.repeat(starts, lengths) + offsets
            columns, values = coordinates[1, selected], all_values[selected]
        else:
            if isinstance(vectors, torch.Tensor):
                vectors = vectors.detach().cpu().float().numpy()
            dense = np.asarray(vectors)[positions]
            rows, columns = np.nonzero(dense)
            values = dense[rows, columns]
            lengths = np.bincount(rows, minlength=len(positions))

        entries = np.rec.fromarrays([columns, values], dtype=_ENTRY_DTYPE)
        return entries, lengths

    def add(self, item: list[dict[str, Any]], vectors: Array) -> None:
        """Add the non-zero entries of each vector (a 2D sparse or dense array) to the cache."""
        import torch

        if vectors.ndim == 1 and len(item) == 1:
            if isinstance(vectors, torch.Tensor) and vectors.is_sparse:
                coalesced = vectors.coalesce()
                indices = coalesced.indices()
                vectors = torch.sparse_coo_tensor(
                    torch.cat((torch.zeros_like(indices), indices), dim=0),
                    coalesced.values(),
                    (1, vectors.shape[0]),
                )
            else:
                vectors = vectors[None, :]
        if vectors.ndim != 2 or len(vectors) != len(item):
            msg = f"Expected one row of vectors per item, got shape {vectors.shape} for {len(item)} items."
            raise ValueError(msg)
        if not item:
            return
        width = int(vectors.shape[1])
        if not width:
            msg = f"Cannot add vectors of width {width} to a cache with dimension {self.vector_dim}."
            raise ValueError(msg)
        is_sparse = isinstance(vectors, torch.Tensor) and vectors.is_sparse
        if self.vector_dim is not None:
            if self.is_sparse != is_sparse:
                raise ValueError(
                    f"SparseCache in {self.directory} stores {'sparse' if self.is_sparse else 'dense'} "
                    f"vectors, but {'sparse' if is_sparse else 'dense'} vectors were added."
                )
            if width != self.vector_dim:
                raise ValueError(
                    f"SparseCache in {self.directory} stores vectors of dimension {self.vector_dim}, "
                    f"but vectors of dimension {width} were added."
                )

        positions, hashes = self._new_items(item)
        if positions:
            entries, lengths = self._nonzero_entries(vectors, positions)
            if self.vector_dim is None:
                self.vector_dim = width
                self.is_sparse = is_sparse
            self._append_items(hashes, entries, lengths)

    def get_vector(
        self, item: dict[str, Any]
    ) -> torch.Tensor | NDArray[np.float32] | None:
        """Retrieve the cached vector, as a sparse 1D tensor or a dense array."""
        stored = self._read(item)
        if stored is None or self.vector_dim is None:
            return None
        entries = cast("NDArray[np.void]", stored)
        indices = entries["index"].astype(np.int64)
        values = np.ascontiguousarray(entries["value"])
        if self.is_sparse:
            import torch

            return torch.sparse_coo_tensor(
                torch.from_numpy(indices)[None, :],
                torch.from_numpy(values),
                (self.vector_dim,),
            ).coalesce()  # `is_coalesced=True` isn't supported by torch 2.0
        dense = np.zeros(self.vector_dim, dtype=np.float32)
        dense[indices] = values
        return dense
