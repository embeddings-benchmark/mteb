from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb._content_hashes import hash_item
from mteb._requires_package import _is_package_available

if TYPE_CHECKING:
    from usearch.index import Index

    from mteb.types import Array

logger = logging.getLogger(__name__)


class USearchCache:
    """USearch-based vector cache that uses a content hash as the lookup key."""

    def __init__(self, directory: str | Path):
        if not _is_package_available("usearch"):
            raise ImportError(
                "USearch is required for USearchCache. Please install with `pip install mteb[usearch]`."
            )

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_file = self.directory / "vectors.usearch"
        self.map_file = self.directory / "index.json"

        self.hash_to_index: dict[str, int] = {}
        self.index: Index | None = None
        self.vector_dim: int | None = None

        logger.info(f"Initialized USearch VectorCacheMap in {self.directory}")
        self.load()

    def add(self, item: list[dict[str, Any]], vectors: Array) -> None:
        """Add one vector per item to the USearch index."""
        from usearch.index import Index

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

        next_key = len(self.hash_to_index)
        pending: dict[str, int] = {}
        vectors_to_add: list[Array] = []
        for entry, vector in zip(item, vectors, strict=True):
            item_hash = hash_item(entry)
            if item_hash in self.hash_to_index or item_hash in pending:
                continue
            pending[item_hash] = next_key + len(vectors_to_add)
            vectors_to_add.append(vector)
        if not vectors_to_add:
            return
        index = self.index
        if index is None:
            index = Index(ndim=dim, metric="l2sq", dtype="f32")
        index.add(
            np.fromiter(pending.values(), dtype=np.uint64),
            np.vstack(vectors_to_add).astype(np.float32),
        )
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
        vector = self.index.get(idx)
        if vector is None:
            msg = f"Vector id {idx} missing for hash {item_hash}"
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)
            return None
        return np.asarray(vector)

    def save(self) -> None:
        """Persist USearch index and mapping to disk."""
        if self.index is not None:
            self.index.save(str(self.index_file))
        with self.map_file.open("w", encoding="utf-8") as f:
            json.dump(self.hash_to_index, f, indent=2)
        logger.info(f"Saved USearch cache to {self.directory}")

    def load(self) -> None:
        """Load USearch index and mapping from disk."""
        from usearch.index import Index

        if self.map_file.exists():
            with self.map_file.open(encoding="utf-8") as f:
                self.hash_to_index = json.load(f)
        if self.index_file.exists():
            try:
                restored = Index.restore(str(self.index_file))
                if restored is None:
                    raise ValueError(f"{self.index_file} is not a USearch index")
                self.index = restored
                self.vector_dim = restored.ndim
                logger.info(f"Loaded USearch index with {len(restored)} vectors")
            except Exception as e:
                logger.error(f"Failed to load USearch index: {e}")
                self.index = None
        else:
            self.index = None

    def close(self) -> None:
        """Close cache."""
        self.save()
        self.index = None

    def __contains__(self, item: dict[str, Any]) -> bool:
        return hash_item(item) in self.hash_to_index

    def __del__(self) -> None:
        self.close()
