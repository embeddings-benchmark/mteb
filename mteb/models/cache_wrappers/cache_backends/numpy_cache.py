from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from mteb._content_hashes import hash_item

if TYPE_CHECKING:
    from mteb.types import Array

logger = logging.getLogger(__name__)


class NumpyCache:
    """Generic vector cache for both text and images."""

    def __init__(self, directory: str | Path, initial_vectors: int = 100_000):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.vectors_file = self.directory / "vectors.npy"
        self.index_file = self.directory / "index.json"
        self.dimension_file = self.directory / "dimension"
        self.hash_to_index: dict[str, int] = {}
        self.vectors: np.memmap[tuple[int, ...], np.dtype[np.floating]] | None = None
        self.vector_dim: int | None = None
        self.initial_vectors = initial_vectors
        logger.info(f"Initialized VectorCacheMap in directory: {self.directory}")

    def add(self, item: list[dict[str, Any]], vectors: Array) -> None:
        """Add one vector per item to the cache."""
        if vectors.ndim == 1 and len(item) == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or len(vectors) != len(item):
            msg = f"Expected one row of vectors per item, got shape {vectors.shape} for {len(item)} items."
            raise ValueError(msg)
        if not item:
            return
        dim = vectors.shape[1]
        if not dim or (self.vector_dim is not None and dim != self.vector_dim):
            msg = f"Cannot add vectors of dimension {dim} to a cache with dimension {self.vector_dim}."
            raise ValueError(msg)

        try:
            if self.vector_dim is None:
                tmp_dimension = self.dimension_file.with_suffix(".tmp")
                tmp_dimension.write_text(str(dim), encoding="utf-8")
                tmp_dimension.replace(self.dimension_file)
                self.vector_dim = dim
                logger.info(f"Initialized vector dimension to {self.vector_dim}")

            # A run interrupted before its first save can leave a dimension without an index.
            if self.vectors is None:
                self.vectors = self._open_vectors_file(dim)

            for entry, vec in zip(item, vectors, strict=True):
                item_hash = hash_item(entry)
                if item_hash in self.hash_to_index:
                    msg = f"Hash collision or duplicate item for hash {item_hash}. Overwriting existing vector."
                    logger.warning(msg)
                    warnings.warn(msg, stacklevel=2)
                    index = self.hash_to_index[item_hash]
                else:
                    index = len(self.hash_to_index)
                    if index >= len(self.vectors):
                        self._double_vectors_file()
                    self.hash_to_index[item_hash] = index

                self.vectors[index] = vec
                logger.debug(
                    f"Added new item-vector pair. Total pairs: {len(self.hash_to_index)}"
                )
        except Exception as e:
            logger.error(f"Error adding item-vector pair: {str(e)}")
            raise

    def _open_vectors_file(
        self, vector_dim: int
    ) -> np.memmap[tuple[int, ...], np.dtype[np.floating]]:
        if not self.vectors_file.exists():
            return np.memmap(
                self.vectors_file,
                dtype="float32",
                mode="w+",
                shape=(self.initial_vectors, vector_dim),
            )

        # np.memmap does not infer a -1 dimension, so derive the row count from the file size
        n_vectors = self.vectors_file.stat().st_size // (
            np.dtype(np.float32).itemsize * vector_dim
        )
        return np.memmap(
            self.vectors_file,
            dtype="float32",
            mode="r+",
            shape=(n_vectors, vector_dim),
        )

    def _double_vectors_file(self) -> None:
        if self.vectors is None or self.vector_dim is None:
            raise RuntimeError("Vectors file not initialized.")
        current_size = len(self.vectors)
        new_size = current_size * 2
        logger.info(f"Doubling vectors file from {current_size} to {new_size} vectors")
        self.vectors.flush()
        new_vectors = np.memmap(
            str(self.vectors_file),
            dtype=np.float32,
            mode="r+",
            shape=(new_size, self.vector_dim),
        )
        new_vectors[:current_size] = self.vectors[:]
        self.vectors = new_vectors

    def _load_dimension(self) -> None:
        if self.dimension_file.exists():
            with self.dimension_file.open(encoding="utf-8") as f:
                self.vector_dim = int(f.read().strip())
            logger.info(
                f"Loaded vector dimension {self.vector_dim} from {self.dimension_file}"
            )
        else:
            msg = "Dimension file not found. Vector dimension remains uninitialized."
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)

    def save(self) -> None:
        """Persist VectorCacheMap to disk."""
        try:
            if self.vectors is not None:
                self.vectors.flush()

            tmp_index_file = self.index_file.with_suffix(".json.tmp")
            with tmp_index_file.open("w", encoding="utf-8") as f:
                json.dump(self.hash_to_index, f, indent=2)
            tmp_index_file.replace(self.index_file)
            logger.info(f"Saved VectorCacheMap to {self.directory}")
        except Exception as e:
            logger.error(f"Error saving VectorCacheMap: {str(e)}")
            raise

    def load(self) -> None:
        """Load VectorCacheMap from disk."""
        try:
            self._load_dimension()
            if self.index_file.exists() and self.vectors_file.exists():
                with self.index_file.open(encoding="utf-8") as f:
                    loaded_index = json.load(f)
                    self.hash_to_index = {
                        str(hash_): int(index)  # Ensure we maintain the correct types
                        for hash_, index in loaded_index.items()
                    }

                if self.vector_dim is not None:
                    self.vectors = self._open_vectors_file(self.vector_dim)
                    logger.info(f"Loaded vectors file with shape: {self.vectors.shape}")
                else:
                    msg = "Vector dimension not set. Unable to load vectors file."
                    logger.warning(msg)
                    warnings.warn(msg, stacklevel=2)
                logger.info(f"Loaded VectorCacheMap from {self.directory}")
            else:
                msg = "No existing files found. Initialized empty VectorCacheMap."
                logger.warning(msg)
                warnings.warn(msg, stacklevel=2)
        except Exception as e:
            logger.error(f"Error loading VectorCacheMap: {str(e)}")
            raise

    def get_vector(self, item: dict[str, Any]) -> Array | None:
        """Retrieve vector from index by hash."""
        if self.vectors is None:
            return None

        try:
            item_hash = hash_item(item)
            if item_hash not in self.hash_to_index:
                logger.debug(f"Item hash not found in index: {item_hash}")
                return None
            index = self.hash_to_index[item_hash]
            vector = cast("np.typing.NDArray[np.floating]", self.vectors[index])
            return vector
        except Exception as e:
            logger.error(f"Error retrieving vector for item: {str(e)}")
            raise

    def __contains__(self, item: dict[str, Any]) -> bool:
        return hash_item(item) in self.hash_to_index

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Delete all ve"""
        if hasattr(self, "vectors") and self.vectors is not None:
            self.vectors.flush()
            del self.vectors
            self.vectors = None
