from __future__ import annotations

import hashlib
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from mteb.models.cache_wrappers.cache_backends.multi_vector_cache import (
    MultiVectorCache,
)
from mteb.models.cache_wrappers.cache_backends.numpy_cache import NumpyCache
from mteb.models.model_meta import (
    _merge_encode_kwargs_into_experiment_kwargs,
    _serialize_experiment_kwargs_to_name,
)
from mteb.models.search_wrappers import _select_loader_rows
from mteb.models.sentence_transformer_wrapper import MultiVectorSearchEncoderWrapper
from mteb.similarity_functions import _to_numpy_compatible, max_sim, pairwise_max_sim

if TYPE_CHECKING:
    from collections.abc import Callable

    from datasets import Dataset
    from numpy.typing import NDArray
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import PromptDict, TaskMetadata
    from mteb.models.cache_wrappers.cache_backend_protocol import (
        CacheBackendProtocol,
    )
    from mteb.models.model_implementations.pylate_models import PylateSearchEncoder
    from mteb.models.model_meta import ModelMeta
    from mteb.models.models_protocols import EncoderProtocol
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)
_EXPERIMENTS_FOLDER_NAME = "experiments"
_TASK_PROMPTS_FOLDER_NAME = "task_prompts"
_MTEB_VERSION_FILE_NAME = "mteb_version"


def _check_mteb_version(cache_path: Path) -> None:
    """Record the mteb version that created a cache, and warn when another version reuses it.

    The cache key doesn't cover mteb's own code, such as a model's default prompts or pooling,
    so a cache created by another version can hold embeddings the current version would compute
    differently.
    """
    from mteb import __version__

    version_file = cache_path / _MTEB_VERSION_FILE_NAME
    if not version_file.exists():
        cache_path.mkdir(parents=True, exist_ok=True)
        version_file.write_text(__version__, encoding="utf-8")
        return
    cached_version = version_file.read_text(encoding="utf-8").strip()
    if cached_version != __version__:
        msg = (
            f"The embeddings in {cache_path} were cached with mteb {cached_version}, but this is mteb "
            f"{__version__}. Changes to the model or task code since then don't apply to the cached "
            "embeddings. Delete the directory to compute them again."
        )
        logger.warning(msg)
        warnings.warn(msg, stacklevel=2)


def _task_prompt_hash(
    prompt: str | PromptDict | None, prompt_type: PromptType | None
) -> str | None:
    """Hash the task prompt used for `prompt_type`, or return ``None`` if the task has none for it.

    Only the prompt of the encoded role counts, so changing a query prompt keeps the cached documents.
    """
    role_prompt: object = prompt
    if prompt is not None and not isinstance(prompt, str):
        role_prompt = prompt.get(prompt_type.value) if prompt_type else None
    if not isinstance(role_prompt, str) or not role_prompt:
        return None
    return hashlib.sha256(role_prompt.encode("utf-8")).hexdigest()


def _to_cpu(vectors: Array) -> Array:
    """Move torch tensors to the CPU, like the cached vectors: dense ones as numpy arrays, sparse ones as tensors.

    Floating point types numpy doesn't support (e.g. bfloat16) are upcast to float32. Ragged lists are
    kept as they are.
    """
    import torch

    if isinstance(vectors, torch.Tensor):
        vectors = cast("torch.Tensor", _to_numpy_compatible(vectors.detach().cpu()))
        return vectors if vectors.is_sparse else vectors.numpy()
    return vectors


class _CachedEncoderBase:
    """Shared caching logic for the cached encoder wrappers."""

    _model: Any  # narrowed by the subclasses

    def __init__(
        self,
        model: EncoderProtocol | MultiVectorSearchEncoderWrapper | PylateSearchEncoder,
        cache_path: str | Path,
        cache_backend: type[CacheBackendProtocol],
    ) -> None:
        self._model = model
        self.cache_path = Path(cache_path)
        self.cache_path.mkdir(parents=True, exist_ok=True)
        self.cache_backend = cache_backend
        self.cache_dict: dict[
            tuple[str, PromptType | None, str | None, str | None], CacheBackendProtocol
        ] = {}
        logger.info(f"Initialized {type(self).__name__}")

    @property
    def mteb_model_meta(self) -> ModelMeta | None:
        """The wrapped model meta data."""
        return cast("ModelMeta | None", self._model.mteb_model_meta)

    def _cached_encode(
        self,
        encode_fn: Callable[..., Array],
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        """Return cached embeddings, encoding only the inputs missing from the cache with `encode_fn`."""
        task_name = task_metadata.name
        try:
            task_prompt_hash = _task_prompt_hash(task_metadata.prompt, prompt_type)
            cache = self._get_or_create_cache(
                task_name,
                prompt_type,
                kwargs,
                task_prompt_hash=task_prompt_hash,
            )

            all_items: Dataset = inputs.dataset  # ty: ignore[invalid-assignment]
            cached_vectors: list[Array] = []
            cached_indices: list[int] = []
            uncached_items: list[dict[str, Any]] = []
            uncached_indices: list[int] = []
            for i, item in enumerate(all_items):
                vector = cache.get_vector(item)
                if vector is not None:
                    cached_vectors.append(vector)
                    cached_indices.append(i)
                else:
                    uncached_items.append(item)
                    uncached_indices.append(i)

            new_vectors = None
            if uncached_items:
                logger.info(f"Encoding {len(uncached_items)} new items")
                new_vectors = _to_cpu(
                    encode_fn(
                        _select_loader_rows(inputs, uncached_indices),
                        task_metadata=task_metadata,
                        hf_split=hf_split,
                        hf_subset=hf_subset,
                        prompt_type=prompt_type,
                        **kwargs,
                    )
                )
                cache.add(uncached_items, new_vectors)
                cache.save()
            else:
                logger.info("All items found in cache")

            # Position of each input in `[*cached_vectors, *new_vectors]`
            order = np.argsort(cached_indices + uncached_indices, kind="stable")
            return self._combine(cached_vectors, new_vectors, order)
        except Exception as e:
            logger.error(f"Error in cached encoding: {str(e)}")
            raise

    @staticmethod
    def _combine(
        cached_vectors: list[Array], new_vectors: Array | None, order: NDArray[np.intp]
    ) -> Array:
        """Combine the cached vectors and the newly encoded ones, in input order."""
        import torch

        parts: list[Array] = []
        if cached_vectors:
            if isinstance(cached_vectors[0], torch.Tensor):
                # Stacking sparse tensors loses their coalesced flag, so coalesce to match the mixed case
                stacked = torch.stack(cast("Any", cached_vectors))
                # Custom backends may return dense tensors, while new dense vectors are numpy arrays
                parts.append(
                    stacked.coalesce() if stacked.is_sparse else _to_cpu(stacked)
                )
            else:
                parts.append(np.stack(cached_vectors))
        if new_vectors is not None:
            parts.append(new_vectors)
        if not parts:
            return np.array([])
        if len(parts) == 1:
            # Either everything was cached or nothing was, so the order is unchanged
            return parts[0]
        if isinstance(parts[0], torch.Tensor):
            combined = torch.cat(cast("Any", parts))
            return combined.index_select(0, torch.from_numpy(order)).coalesce()
        return cast("Array", np.concatenate(parts)[order])

    def _experiment_name(self, encode_kwargs: dict[str, Any]) -> str | None:
        """Serialize the settings that change the produced embeddings into a directory name.

        This mirrors the experiment namespacing used by the result cache so that, e.g.,
        an evaluation run with ``encode_kwargs={"precision": "int8"}`` does not reuse (or
        overwrite) the cached float embeddings of the default run. Both ablation
        parameters carried on the wrapped model's ``experiment_kwargs`` and the encode
        kwargs that can change the embeddings (all but e.g. ``batch_size``) are taken into account.
        """
        meta = self.mteb_model_meta
        experiment_kwargs = _merge_encode_kwargs_into_experiment_kwargs(
            meta.experiment_kwargs if meta is not None else None, encode_kwargs
        )

        return _serialize_experiment_kwargs_to_name(experiment_kwargs or None)

    def _get_or_create_cache(
        self,
        task_name: str,
        prompt_type: PromptType | None,
        encode_kwargs: dict[str, Any] | None = None,
        *,
        task_prompt_hash: str | None = None,
    ) -> CacheBackendProtocol:
        """Get or create cache for the wrapped model and a specific task, prompt type and experiment.

        Args:
            task_name: Name of the task
            prompt_type: Prompt role used to encode the inputs
            encode_kwargs: Keyword arguments forwarded to the wrapped model's ``encode``.
                Settings that change the embeddings (e.g. ``precision`` or ``truncate_dim``) namespace the cache.
            task_prompt_hash: Hash of the task metadata prompt for `prompt_type`, if there is one.

        Returns:
            Cache backend instance for the task
        """
        experiment_name = self._experiment_name(encode_kwargs or {})
        cache_key = (task_name, prompt_type, experiment_name, task_prompt_hash)
        if cache_key not in self.cache_dict:
            cache_path = self.cache_path
            meta = self.mteb_model_meta
            if meta is not None and meta.name is not None:
                cache_path = (
                    cache_path
                    / meta.model_name_as_path()
                    / (meta.revision or "no_revision_available")
                )
            cache_path /= task_name
            if task_prompt_hash is not None:
                cache_path = cache_path / _TASK_PROMPTS_FOLDER_NAME / task_prompt_hash
            if experiment_name is not None:
                cache_path = cache_path / _EXPERIMENTS_FOLDER_NAME / experiment_name
            if prompt_type is not None:
                cache_path /= prompt_type.value
            _check_mteb_version(cache_path)
            cache = self.cache_backend(cache_path)
            cache.load()
            self.cache_dict[cache_key] = cache
        return self.cache_dict[cache_key]

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Unload cache from memory."""
        # `cache_dict` is missing if `__init__` rejected the model
        for cache in list(getattr(self, "cache_dict", {}).values()):
            cache.close()


class CachedEmbeddingWrapper(_CachedEncoderBase):
    """Wraps an encoder and caches embeddings for text, images, audio, and video.

    Dense embeddings are cached with [`NumpyCache`][mteb.models.cache_wrappers.cache_backends.NumpyCache]
    by default. For sparse encoders, pass
    [`SparseCache`][mteb.models.cache_wrappers.cache_backends.SparseCache] as `cache_backend`. Multi-vector
    (late-interaction) models are cached with [`CachedMultiVectorWrapper`][mteb.models.CachedMultiVectorWrapper].

    Examples:
        >>> import mteb
        >>> from mteb.models.cache_wrappers import CachedEmbeddingWrapper
        >>> from pathlib import Path
        >>> model = mteb.get_model("sentence-transformers/all-MiniLM-L6-v2")
        >>> cache_path = Path.cwd() / "cache"
        >>> cached_model = CachedEmbeddingWrapper(model, cache_path)
        >>> task = mteb.get_task("NanoArguAnaRetrieval")
        >>> mteb.evaluate(cached_model, task)
    """

    _model: EncoderProtocol

    def __init__(
        self,
        model: EncoderProtocol,
        cache_path: str | Path,
        cache_backend: type[CacheBackendProtocol] = NumpyCache,
    ) -> None:
        """Init

        Args:
            model: Model to be wrapped.
            cache_path: Path to the directory where cached embeddings are stored.
            cache_backend: Cache backend class to use for storing embeddings.
        """
        if not hasattr(model, "encode") and hasattr(model, "_encode"):
            raise ValueError(
                "Multi-vector models don't expose an 'encode' method. Use CachedMultiVectorWrapper instead."
            )
        if not hasattr(model, "encode"):
            raise ValueError("Model must have an 'encode' method.")
        super().__init__(model, cache_path, cache_backend)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> Array:
        """Encodes the given sentences using the encoder.

        Args:
            inputs: Batch of inputs to encode.
            task_metadata: The metadata of the task.
            hf_split: Split of current task
            hf_subset: Subset of current task
            prompt_type: The name type of prompt. (query or passage)
            batch_size: Batch size
            **kwargs: Additional arguments to pass to the encoder.

        Returns:
            The encoded input in a numpy array or torch tensor of the shape (Number of sentences) x (Embedding dimension).
        """
        return self._cached_encode(
            self._model.encode,
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            batch_size=batch_size,
            **kwargs,
        )

    def similarity(
        self,
        embeddings1: Array,
        embeddings2: Array,
    ) -> Array:
        """Refer to [EncoderProtocol.similarity][mteb.models.EncoderProtocol.similarity] for more details."""
        return self._model.similarity(embeddings1, embeddings2)

    def similarity_pairwise(
        self,
        embeddings1: Array,
        embeddings2: Array,
    ) -> Array:
        """Refer to [EncoderProtocol.similarity][mteb.models.EncoderProtocol.similarity_pairwise] for more details."""
        return self._model.similarity_pairwise(embeddings1, embeddings2)


class CachedMultiVectorWrapper(MultiVectorSearchEncoderWrapper, _CachedEncoderBase):
    """Wraps a multi-vector (late-interaction) model and caches its per-token embeddings.

    Like the wrapped model, it only supports search (retrieval and reranking) tasks. Search uses
    exact MaxSim, also for models with their own search, such as PyLate models (which search a
    PLAID index), so their scores can differ slightly from an uncached run.

    Examples:
        >>> import mteb
        >>> from mteb.models import CachedMultiVectorWrapper
        >>> model = mteb.get_model("lightonai/LateOn")
        >>> cached_model = CachedMultiVectorWrapper(model, "cache")
        >>> task = mteb.get_task("NanoArguAnaRetrieval")
        >>> mteb.evaluate(cached_model, task)
    """

    _model: MultiVectorSearchEncoderWrapper | PylateSearchEncoder

    def __init__(
        self,
        model: MultiVectorSearchEncoderWrapper | PylateSearchEncoder,
        cache_path: str | Path,
        cache_backend: type[CacheBackendProtocol] = MultiVectorCache,
    ) -> None:
        """Init

        Args:
            model: Multi-vector model to be wrapped, e.g. a [`MultiVectorWrapper`][mteb.models.MultiVectorWrapper]
                or a PyLate model.
            cache_path: Path to the directory where cached embeddings are stored.
            cache_backend: Cache backend class to use for storing embeddings.
        """
        if not hasattr(model, "_encode"):
            raise ValueError("Model must have an '_encode' method.")
        super().__init__(model, cache_path, cache_backend)
        self.corpus_chunk_size = getattr(
            model,
            "corpus_chunk_size",
            MultiVectorSearchEncoderWrapper.corpus_chunk_size,
        )

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute the MaxSim similarity, with the wrapped model's `similarity` if it has one."""
        similarity = getattr(self._model, "similarity", max_sim)
        return similarity(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute the pairwise MaxSim similarity, with the wrapped model's `similarity_pairwise` if it has one."""
        similarity = getattr(self._model, "similarity_pairwise", pairwise_max_sim)
        return similarity(embeddings1, embeddings2)

    def _encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        return self._cached_encode(
            self._model._encode,  # type: ignore[union-attr] # ty: ignore[missing-union-attribute]
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )

    @staticmethod
    def _combine(
        cached_vectors: list[Array], new_vectors: Array | None, order: NDArray[np.intp]
    ) -> Array:
        """Combine the cached and newly encoded per-token embeddings into one list, in input order."""
        import torch

        combined = [*cached_vectors, *(new_vectors if new_vectors is not None else [])]
        # A list of `(num_tokens, dim)` tensors, typed as `Array` like the wrapped `_encode`.
        # Models may return numpy arrays, while cached embeddings are tensors.
        return cast("Array", [torch.as_tensor(combined[i]).cpu() for i in order])
