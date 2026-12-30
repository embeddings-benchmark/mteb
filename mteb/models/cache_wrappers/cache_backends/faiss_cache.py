from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from mteb._content_hashes import hash_item
from mteb._requires_package import _is_package_available

if TYPE_CHECKING:
    import faiss

    from mteb.types import Array

logger = logging.getLogger(__name__)


class FaissCache:
    """FAISS-based vector cache that uses embeddings directly as lookup keys."""

    def __init__(self, directory: str | Path):
        if not _is_package_available("faiss"):
            raise ImportError(
                "FAISS is required for FaissCache. Please install with `pip install mteb[faiss-cpu]`."
            )

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_file = self.directory / "vectors.faiss"
        self.map_file = self.directory / "index.json"

        self.hash_to_index: dict[str, int] = {}
        self.index: faiss.Index | None = None
        self.vector_dim: int | None = None

        logger.info(f"Initialized FAISS VectorCacheMap in {self.directory}")
        self.load()

    def add(self, item: list[dict[str, Any]], vectors: Array) -> None:
        """Add one vector per item to the FAISS index."""
        import faiss

        if vectors.ndim == 1 and len(item) == 1:
            vectors = vectors[None, :]
        if vectors.ndim != 2 or len(vectors) != len(item):
            msg = f"Expected one row of vectors per item, got shape {vectors.shape} for {len(item)} items."
            raise ValueError(msg)
        if not item:
            return
        dim = int(vectors.shape[1])
        if not dim or (self.vector_dim is not None and dim != self.vector_dim):
            msg = f"Cannot add vectors of dimension {dim} to a cache with dimension {self.vector_dim}."
            raise ValueError(msg)

        # A save stopped before `index.json` was written leaves more vectors than hashes.
        start_id = self.index.ntotal if self.index is not None else 0
        pending: dict[str, int] = {}
        vectors_to_add: list[Array] = []
        for entry, vector in zip(item, vectors, strict=True):
            item_hash = hash_item(entry)
            if item_hash in self.hash_to_index or item_hash in pending:
                continue
            # IDs must follow the order of the vectors actually appended to the
            # index, so skipped duplicates must not advance the ID.
            pending[item_hash] = start_id + len(vectors_to_add)
            vectors_to_add.append(vector)
        if not vectors_to_add:
            return
        vectors_array = np.vstack(vectors_to_add).astype(np.float32)
        index = self.index if self.index is not None else faiss.IndexFlatL2(dim)
        index.add(vectors_array)
        self.index = index
        self.vector_dim = dim
        self.hash_to_index.update(pending)

    def get_vector(self, item: dict[str, Any]) -> Array | None:
        """Retrieve vector from index by hash."""
        if self.index is None:
            return None
        item_hash = hash_item(item)
        if item_hash not in self.hash_to_index:
            return None
        idx = self.hash_to_index[item_hash]
        try:
            reconstructed = cast(
                "np.typing.NDArray[np.floating]", self.index.reconstruct(idx)
            )
            return reconstructed
        except Exception:
            msg = f"Vector id {idx} missing for hash {item_hash}"
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)
            return None

    def save(self) -> None:
        """Persist FAISS index and mapping to disk."""
        import faiss

        if self.index is not None:
            faiss.write_index(self.index, str(self.index_file))
        with self.map_file.open("w", encoding="utf-8") as f:
            json.dump(self.hash_to_index, f, indent=2)
        logger.info(f"Saved FAISS cache to {self.directory}")

    def load(self) -> None:
        """Load FAISS index and mapping from disk."""
        import faiss

        self.hash_to_index = {}
        if self.map_file.exists():
            try:
                with self.map_file.open(encoding="utf-8") as f:
                    self.hash_to_index = json.load(f)
            except json.JSONDecodeError as e:
                logger.warning(
                    "Ignoring invalid FAISS cache mapping %s: %s", self.map_file, e
                )
        if self.index_file.exists():
            try:
                self.index = faiss.read_index(str(self.index_file))
                self.vector_dim = self.index.d
                logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
            except Exception as e:
                logger.error(f"Failed to load FAISS index: {e}")
                self.index = None
        else:
            self.index = None
        if self.index is None:
            # Without their index, these IDs would point to the vectors added next.
            self.hash_to_index = {}

    def close(self) -> None:
        """Close cache."""
        self.save()
        self.index = None

    def __contains__(self, item: dict[str, Any]) -> bool:
        return hash_item(item) in self.hash_to_index

    def __del__(self) -> None:
        self.close()
