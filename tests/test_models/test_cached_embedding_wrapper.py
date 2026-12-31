from __future__ import annotations

import json
import shutil
import warnings
import weakref
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from datasets import Dataset, Image
from PIL import Image as PILImage
from torch.utils.data import DataLoader

import mteb
from mteb._content_hashes import hash_item
from mteb._create_dataloaders import _custom_collate_fn
from mteb.abstasks import AbsTask
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.mocks.mock_tasks import (
    MockImageTextPairClassificationTask,
    MockMultiChoiceTask,
    MockRerankingTask,
    MockRetrievalTask,
    MockVideoAudioTextRetrievalVAT2T,
)
from mteb.models import MultiVectorSearchEncoderWrapper
from mteb.models.cache_wrappers.cache_backend_protocol import CacheBackendProtocol
from mteb.models.cache_wrappers.cache_backends.faiss_cache import FaissCache
from mteb.models.cache_wrappers.cache_backends.multi_vector_cache import (
    MultiVectorCache,
)
from mteb.models.cache_wrappers.cache_backends.numpy_cache import NumpyCache
from mteb.models.cache_wrappers.cache_backends.sparse_cache import SparseCache
from mteb.models.cache_wrappers.cache_backends.usearch_cache import USearchCache
from mteb.models.cache_wrappers.cache_wrapper import (
    CachedEmbeddingWrapper,
    CachedMultiVectorWrapper,
)
from mteb.models.model_implementations.random_baseline import (
    RandomEncoderBaseline,
    RandomSparseEncoderBaseline,
    _key_to_multi_vector,
)
from mteb.models.models_protocols import EncoderProtocol
from mteb.similarity_functions import max_sim, pairwise_max_sim
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Callable

    from mteb.types import Array, BatchedInput


class DummyModel(RandomEncoderBaseline):
    call_count = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mteb_model_meta = mteb.get_model_meta("mteb/baseline-random-encoder")

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        self.call_count += 1

        if task_metadata.name == "DummyFirstTask":
            # change inputs to simulate instruction processing
            old_inputs = inputs.dataset
            old_inputs = old_inputs.map(
                lambda x: {"text": x["text"] + " (first task processed)"}
            )
            inputs = DataLoader(old_inputs, batch_size=inputs.batch_size)
        embeddings = super().encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )
        if prompt_type is None:
            return embeddings
        prompt_offset = 1.0 if prompt_type is PromptType.query else 2.0
        return embeddings + prompt_offset


@pytest.mark.parametrize(
    ("dtype_name", "expected_dtype"),
    [
        ("bfloat16", "float32"),
        ("float8_e4m3fn", "float32"),
        ("float8_e5m2", "float32"),
        ("float16", "float16"),
        ("float32", "float32"),
        ("float64", "float64"),
        ("int8", "int8"),
        ("uint8", "uint8"),
    ],
)
def test_tensor_cache_roundtrip(tmp_path, dtype_name, expected_dtype):
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        pytest.skip(f"{dtype_name} is not available in this PyTorch version")

    dl = DataLoader(Dataset.from_dict({"text": ["a", "b", "c"]}), batch_size=2)
    kwargs = {
        "task_metadata": MockRetrievalTask().metadata,
        "hf_split": "test",
        "hf_subset": "default",
    }
    model = DummyModel(
        "test_model", revision=None, array_framework="torch", dtype=dtype
    )
    reference = DummyModel(
        "test_model", revision=None, array_framework="torch", dtype=dtype
    )
    expected = reference.encode(dl, **kwargs).to(getattr(torch, expected_dtype)).numpy()
    wrapper = CachedEmbeddingWrapper(model, tmp_path)

    fresh = wrapper.encode(dl, **kwargs)
    assert fresh.dtype == np.dtype(expected_dtype)
    np.testing.assert_array_equal(fresh, expected)
    assert model.call_count == 1

    np.testing.assert_array_equal(wrapper.encode(dl, **kwargs), expected)
    assert model.call_count == 1

    wrapper.close()
    restored = CachedEmbeddingWrapper(model, tmp_path)
    np.testing.assert_array_equal(restored.encode(dl, **kwargs), expected)
    assert model.call_count == 1
    restored.close()


class TestCachedEmbeddingWrapper:
    @pytest.fixture
    def cache_dir(self, tmp_path: Path):
        cache_path = tmp_path / "test_cache"
        yield cache_path
        # Cleanup after test
        if cache_path.exists():
            shutil.rmtree(cache_path)

    @pytest.mark.parametrize(
        "cache_backend",
        [
            NumpyCache,
            FaissCache,
            USearchCache,
        ],
    )
    def test_caching_functionality(  # noqa: PLR0914
        self, cache_dir, cache_backend: type[CacheBackendProtocol]
    ):
        if cache_backend is FaissCache:
            try:
                import faiss  # noqa: F401
            except ImportError:
                pytest.skip("faiss is not installed")
        if cache_backend is USearchCache:
            pytest.importorskip("usearch")

        # Create a dummy model
        dummy_model = DummyModel("test_model", revision=None)
        first_task_metadata = TaskMetadata(
            name="DummyFirstTask",
            description="Dummy task metadata",
            dataset={"path": "test", "revision": "test"},
            type="Classification",
            eval_langs=["eng-Latn"],
            main_score="accuracy",
        )
        second_task_metadata = first_task_metadata.model_copy()
        second_task_metadata.name = "DummySecondTask"

        # Create the wrapper
        wrapped_model = CachedEmbeddingWrapper(
            dummy_model, cache_dir, cache_backend=cache_backend
        )

        # Simulate data
        first_task_texts = DataLoader(
            Dataset.from_dict(
                {
                    "text": [
                        "What is the effect of vitamin C on common cold?",
                        "How does exercise affect cardiovascular health?",
                    ]
                }
            )
        )
        second_task_texts = DataLoader(
            Dataset.from_dict(
                {
                    "text": [
                        "Vitamin C supplementation does not significantly reduce the incidence of common cold.",
                        "Regular exercise improves cardiovascular health by strengthening the heart and reducing blood pressure.",
                        "The impact of vitamin C on common cold duration is minimal according to recent studies.",
                    ]
                }
            )
        )

        # First call - should use the model to compute embeddings
        first_task_embeddings1 = wrapped_model.encode(
            first_task_texts,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        second_task_embeddings1 = wrapped_model.encode(
            second_task_texts,
            task_metadata=second_task_metadata,
            hf_subset="test",
            hf_split="test",
        )

        assert dummy_model.call_count == 2  # One call for queries, one for corpus

        # Second call - should use cached embeddings
        first_task_embeddings2 = wrapped_model.encode(
            first_task_texts,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        second_task_embeddings2 = wrapped_model.encode(
            second_task_texts,
            task_metadata=second_task_metadata,
            hf_subset="test",
            hf_split="test",
        )

        assert dummy_model.call_count == 2  # No additional calls to the model

        # Verify that the embeddings are the same
        np.testing.assert_allclose(first_task_embeddings1, first_task_embeddings2)
        np.testing.assert_allclose(second_task_embeddings1, second_task_embeddings2)

        model_cache_dir = cache_dir / "mteb__baseline-random-encoder" / "2"
        if cache_backend is NumpyCache:
            # Verify that cache files were created
            assert (model_cache_dir / first_task_metadata.name / "vectors.npy").exists()
            assert (model_cache_dir / first_task_metadata.name / "index.json").exists()
            assert (
                model_cache_dir / second_task_metadata.name / "vectors.npy"
            ).exists()
            assert (model_cache_dir / second_task_metadata.name / "index.json").exists()
        else:
            vector_file = (
                "vectors.usearch" if cache_backend is USearchCache else "vectors.faiss"
            )
            assert (model_cache_dir / first_task_metadata.name / "index.json").exists()
            assert (model_cache_dir / first_task_metadata.name / vector_file).exists()
            assert (model_cache_dir / second_task_metadata.name / "index.json").exists()
            assert (model_cache_dir / second_task_metadata.name / vector_file).exists()

        # Pass first dataloader with second task metadata - should compute new embeddings
        first_task_embeddings_new_meta = wrapped_model.encode(
            first_task_texts,
            task_metadata=second_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        assert dummy_model.call_count == 3  # One additional call for new task metadata
        assert not np.allclose(first_task_embeddings1, first_task_embeddings_new_meta)

        # Test with a new query - should use cache for existing queries and compute for new one
        new_queries = DataLoader(
            Dataset.from_dict({"text": ["What is the role of insulin in diabetes?"]})
        )
        first_task_embeddings3 = wrapped_model.encode(
            new_queries,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )

        assert dummy_model.call_count == 4  # One additional call for the new query
        assert first_task_embeddings3.shape == (1, dummy_model.embedding_dim)

        # try with a cached query only
        _ = wrapped_model.encode(
            first_task_texts,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        assert dummy_model.call_count == 4

        first_task_model_embeddings = wrapped_model.encode(
            first_task_texts,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )

        second_task_model_embeddings = wrapped_model.encode(
            second_task_texts,
            task_metadata=second_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        np.testing.assert_allclose(first_task_embeddings1, first_task_model_embeddings)
        np.testing.assert_allclose(
            second_task_embeddings1, second_task_model_embeddings
        )

        text_partly_cached = DataLoader(
            Dataset.from_dict(
                {
                    "text": [
                        "What is the effect of vitamin C on common cold?",
                        "New unseen query about health benefits of meditation.",
                        "What is the effect of vitamin C on common cold?",
                    ]
                }
            )
        )
        model_encode = dummy_model.encode(
            text_partly_cached,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        cached_model_encode = wrapped_model.encode(
            text_partly_cached,
            task_metadata=first_task_metadata,
            hf_subset="test",
            hf_split="test",
        )
        np.testing.assert_allclose(model_encode, cached_model_encode)

        wrapped_model.close()  # delete to allow cleanup on Windows

    def test_cache_isolated_by_prompt_type(self, cache_dir: Path):
        model = DummyModel("test_model", revision=None)
        wrapped_model = CachedEmbeddingWrapper(model, cache_dir)
        task_metadata = MockRetrievalTask().metadata
        inputs = DataLoader(
            Dataset.from_dict({"id": ["1"], "title": [""], "text": ["same input"]})
        )

        def cached_encode(prompt_type: PromptType):
            return wrapped_model.encode(
                inputs,
                task_metadata=task_metadata,
                hf_subset="default",
                hf_split="test",
                prompt_type=prompt_type,
            )

        try:
            query_embeddings = cached_encode(PromptType.query)
            document_embeddings = cached_encode(PromptType.document)
            cached_query_embeddings = cached_encode(PromptType.query)
            cached_document_embeddings = cached_encode(PromptType.document)
        finally:
            wrapped_model.close()

        assert not np.array_equal(document_embeddings, query_embeddings)
        np.testing.assert_allclose(cached_query_embeddings, query_embeddings)
        np.testing.assert_allclose(cached_document_embeddings, document_embeddings)
        assert model.call_count == 2

    @pytest.mark.parametrize(
        "prompts",
        [
            ("first instruction", "second instruction"),
            ({"query": "first instruction"}, {"query": "second instruction"}),
        ],
    )
    def test_cache_isolated_by_task_prompt(
        self,
        cache_dir: Path,
        prompts: tuple[str | dict[str, str], str | dict[str, str]],
    ):
        model = DummyModel("test_model", revision=None)
        inputs = DataLoader(Dataset.from_dict({"text": ["same text"]}))
        base_metadata = MockRetrievalTask().metadata
        first_metadata = base_metadata.model_copy(update={"prompt": prompts[0]})
        second_metadata = base_metadata.model_copy(update={"prompt": prompts[1]})

        def encode(task_metadata: TaskMetadata, prompt_type: PromptType) -> Array:
            wrapper = CachedEmbeddingWrapper(model, cache_dir)
            try:
                return wrapper.encode(
                    inputs,
                    task_metadata=task_metadata,
                    hf_subset="default",
                    hf_split="test",
                    prompt_type=prompt_type,
                )
            finally:
                wrapper.close()

        first = encode(first_metadata, PromptType.query)
        encode(second_metadata, PromptType.query)
        assert model.call_count == 2
        np.testing.assert_allclose(encode(first_metadata, PromptType.query), first)
        assert model.call_count == 2

        encode(first_metadata, PromptType.document)
        encode(second_metadata, PromptType.document)
        # Query-only prompts don't apply to documents, so they share one cache
        assert model.call_count == (4 if isinstance(prompts[0], str) else 3)

    def test_cache_reused_by_new_wrapper(self, cache_dir: Path):
        model = DummyModel("test_model", revision=None)
        task_metadata = MockRetrievalTask().metadata
        inputs = DataLoader(Dataset.from_dict({"text": ["first", "second"]}))

        def encode_with_new_wrapper():
            wrapped_model = CachedEmbeddingWrapper(model, cache_dir)
            try:
                return wrapped_model.encode(
                    inputs,
                    task_metadata=task_metadata,
                    hf_subset="default",
                    hf_split="test",
                )
            finally:
                wrapped_model.close()

        embeddings = encode_with_new_wrapper()
        cached_embeddings = encode_with_new_wrapper()

        np.testing.assert_allclose(cached_embeddings, embeddings)
        assert model.call_count == 1

    def test_cache_warns_for_other_mteb_version(self, cache_dir: Path):
        model = DummyModel("test_model", revision=None)
        task_metadata = MockRetrievalTask().metadata
        version_file = (
            cache_dir
            / "mteb__baseline-random-encoder"
            / "2"
            / task_metadata.name
            / "mteb_version"
        )
        version_file.parent.mkdir(parents=True)
        version_file.write_text("0.0.1", encoding="utf-8")

        wrapped_model = CachedEmbeddingWrapper(model, cache_dir)
        try:
            with pytest.warns(UserWarning, match="cached with mteb 0.0.1"):
                wrapped_model.encode(
                    DataLoader(Dataset.from_dict({"text": ["text"]})),
                    task_metadata=task_metadata,
                    hf_subset="default",
                    hf_split="test",
                )
        finally:
            wrapped_model.close()

    @pytest.mark.parametrize(
        "metadata_update",
        [{"name": "mteb/other-encoder"}, {"revision": "3"}],
        ids=["different-name", "different-revision"],
    )
    def test_cache_isolated_by_model(
        self, cache_dir: Path, metadata_update: dict[str, str]
    ):
        first_model = DummyModel("test_model", revision=None)
        second_model = DummyModel("test_model", revision=None, embed_dim=16)
        second_model.mteb_model_meta = first_model.mteb_model_meta.model_copy(
            update=metadata_update
        )
        task_metadata = MockRetrievalTask().metadata
        inputs = DataLoader(Dataset.from_dict({"text": ["same input"]}))

        def cached_encode(model: DummyModel):
            wrapped_model = CachedEmbeddingWrapper(model, cache_dir)
            try:
                return wrapped_model.encode(
                    inputs,
                    task_metadata=task_metadata,
                    hf_subset="default",
                    hf_split="test",
                )
            finally:
                wrapped_model.close()

        first_embeddings = cached_encode(first_model)
        second_embeddings = cached_encode(second_model)

        assert second_model.call_count == 1
        assert second_embeddings.shape == (1, 16)
        assert first_embeddings.shape != second_embeddings.shape

    @pytest.mark.parametrize(
        ("experiment_kwargs", "experiment_name"),
        [
            ({"precision": "int8"}, "output_dtypes_int8"),
            ({"truncate_dim": 8}, "truncate_dim_8"),
        ],
    )
    def test_cache_isolated_by_experiment(
        self,
        cache_dir: Path,
        experiment_kwargs: dict[str, Any],
        experiment_name: str,
    ):
        """Runs that produce different embeddings (e.g. a ``precision`` encode kwarg)
        must not share the embedding cache with the default run.

        Regression test for https://github.com/embeddings-benchmark/mteb/issues/5394
        """
        model = DummyModel("test_model", revision=None)
        wrapped_model = CachedEmbeddingWrapper(model, cache_dir)
        task_metadata = MockRetrievalTask().metadata
        inputs = DataLoader(Dataset.from_dict({"id": ["1"], "text": ["same input"]}))

        def cached_encode(**kwargs: Any):
            return wrapped_model.encode(
                inputs,
                task_metadata=task_metadata,
                hf_subset="default",
                hf_split="test",
                **kwargs,
            )

        try:
            default_embeddings = cached_encode()
            experiment_embeddings = cached_encode(**experiment_kwargs)
            cached_default = cached_encode(batch_size=1, show_progress_bar=False)
            cached_experiment = cached_encode(**experiment_kwargs)
        finally:
            wrapped_model.close()

        # the experiment re-encoded instead of reusing the default cache entry
        assert model.call_count == 2
        np.testing.assert_allclose(cached_default, default_embeddings)
        np.testing.assert_allclose(cached_experiment, experiment_embeddings)
        model_cache_dir = cache_dir / "mteb__baseline-random-encoder" / "2"
        assert (model_cache_dir / task_metadata.name / "vectors.npy").exists()
        assert (
            model_cache_dir
            / task_metadata.name
            / "experiments"
            / experiment_name
            / "vectors.npy"
        ).exists()


@pytest.mark.parametrize(
    "cache_backend", [NumpyCache, FaissCache, SparseCache, USearchCache]
)
@pytest.mark.parametrize(
    ("count", "shape"),
    [(1, (2, 4)), (2, (4,)), (1, (1, 2, 4)), (1, (1, 0))],
    ids=["count-mismatch", "1d-multi-item", "3d", "zero-dim"],
)
def test_cache_rejects_invalid_initial_batch(
    tmp_path: Path,
    cache_backend: type[NumpyCache | FaissCache | SparseCache | USearchCache],
    count: int,
    shape: tuple[int, ...],
) -> None:
    if cache_backend is FaissCache:
        pytest.importorskip("faiss")
    if cache_backend is USearchCache:
        pytest.importorskip("usearch")
    items = [{"text": str(i)} for i in range(count)]
    with closing(cache_backend(tmp_path)) as cache:
        with pytest.raises(ValueError, match="vectors"):
            cache.add(items, np.ones(shape))
        assert cache.vector_dim is None
        assert all(item not in cache for item in items)
        if isinstance(cache, (FaissCache, USearchCache)):
            assert cache.index is None
        if isinstance(cache, SparseCache):
            assert cache.is_sparse is None


@pytest.mark.parametrize(
    "cache_backend", [NumpyCache, FaissCache, SparseCache, USearchCache]
)
def test_cache_preserves_vectors_after_invalid_batch(
    tmp_path: Path,
    cache_backend: type[NumpyCache | FaissCache | SparseCache | USearchCache],
) -> None:
    if cache_backend is FaissCache:
        pytest.importorskip("faiss")
    if cache_backend is USearchCache:
        pytest.importorskip("usearch")
    existing, new = {"text": "existing"}, {"text": "new"}
    with closing(cache_backend(tmp_path)) as cache:
        cache.add([], np.empty((0, 4)))
        assert cache.vector_dim is None
        cache.add([existing], np.array([[1.0, 2.0]]))
        for shape in [(1, 2), (2, 1)]:
            with pytest.raises(ValueError, match="vectors"):
                cache.add([existing, new], np.ones(shape))
            assert new not in cache
            np.testing.assert_array_equal(cache.get_vector(existing), [1, 2])
            if isinstance(cache, FaissCache):
                assert cache.index is not None and cache.index.ntotal == 1
            if isinstance(cache, USearchCache):
                assert cache.index is not None and len(cache.index) == 1

        cache.add([new], np.array([3.0, 4.0]))
        cache.save()

    with closing(cache_backend(tmp_path)) as reopened:
        reopened.load()
        np.testing.assert_array_equal(reopened.get_vector(existing), [1, 2])
        np.testing.assert_array_equal(reopened.get_vector(new), [3, 4])


@pytest.mark.parametrize(
    "stopped", ["during vectors.faiss", "before index.json", "during index.json"]
)
def test_faiss_cache_after_interrupted_save(tmp_path: Path, stopped: str) -> None:
    pytest.importorskip("faiss")
    index_file, map_file = tmp_path / "vectors.faiss", tmp_path / "index.json"
    old, lost, new = {"text": "old"}, {"text": "lost"}, {"text": "new"}
    with closing(FaissCache(tmp_path)) as cache:
        cache.add([old], np.array([[1.0, 2.0]]))
        cache.save()
        saved_map = map_file.read_text()
        cache.add([lost], np.array([[3.0, 4.0]]))
    if stopped == "during vectors.faiss":
        index_file.write_bytes(index_file.read_bytes()[:20])
    map_file.write_text(saved_map[:-1] if stopped == "during index.json" else saved_map)

    with closing(FaissCache(tmp_path)) as recovered:
        recovered.add([new], np.array([[5.0, 6.0]]))
        np.testing.assert_array_equal(recovered.get_vector(new), [5, 6])
        assert recovered.get_vector(lost) is None
        if stopped == "before index.json":
            np.testing.assert_array_equal(recovered.get_vector(old), [1, 2])
        else:
            assert recovered.get_vector(old) is None


def test_sparse_cache_1d_vector(tmp_path: Path) -> None:
    a, b = {"text": "a"}, {"text": "b"}
    vec = torch.sparse_coo_tensor([[0, 2]], [1.0, 2.0], (5,))
    with closing(SparseCache(tmp_path)) as cache:
        with pytest.raises(ValueError, match="vectors"):
            cache.add([a, b], vec)
        assert cache.is_sparse is None
        cache.add([a], vec)
        cached = cache.get_vector(a)
        assert isinstance(cached, torch.Tensor) and cached.is_sparse
        torch.testing.assert_close(cached.to_dense(), vec.to_dense())


def test_numpy_cache_after_interrupted_run(tmp_path: Path) -> None:
    first, second = {"text": "first"}, {"text": "second"}
    with closing(NumpyCache(tmp_path)) as cache:
        cache.add([first], np.array([[1.0, 2.0]]))  # stopped before the first save

    with closing(NumpyCache(tmp_path)) as cache:
        cache.load()
        cache.add([first], np.array([[1.0, 2.0]]))
        cache.save()
        cache.add([second], np.array([[3.0, 4.0]]))
        # Block the temporary index write without touching the saved index.
        (tmp_path / "index.json.tmp").mkdir()
        with pytest.raises(OSError, match=r"index\.json\.tmp"):
            cache.save()

    with closing(NumpyCache(tmp_path)) as cache:
        cache.load()
        np.testing.assert_array_equal(cache.get_vector(first), [1, 2])
        assert second not in cache


@pytest.mark.parametrize(
    ("texts", "shapes"),
    [
        (["a"], [(2, 4), (2, 6)]),
        (["a", "b"], [(2, 4)]),
        (["a", "a"], [(2, 4), (2, 6)]),
        (["a"], [(2, 0)]),
        (["a"], [(4,)]),
        (["a"], [(1, 2, 4)]),
    ],
    ids=["extra-vector", "too-few", "duplicate-dim", "zero-dim", "1d", "3d"],
)
def test_multi_vector_cache_rejects_invalid_initial_batch(
    tmp_path: Path, texts: list[str], shapes: list[tuple[int, ...]]
) -> None:
    items = [{"text": text} for text in texts]
    with closing(MultiVectorCache(tmp_path)) as cache:
        with pytest.raises(ValueError, match="item|shape"):
            cache.add(items, [np.ones(shape) for shape in shapes])
        assert cache.vector_dim is None
        assert cache.torch_dtype is None
        assert cache.hash_to_range == {}


def test_multi_vector_cache_validates_cached_items(tmp_path: Path) -> None:
    item = {"text": "a"}
    with closing(MultiVectorCache(tmp_path)) as cache:
        cache.add([], [])
        assert cache.vector_dim is None
        cache.add([item], [np.empty((0, 4))])
        with pytest.raises(ValueError, match="item"):
            cache.add([item], [])
        with pytest.raises(ValueError, match=r"\(num_tokens, 4\)"):
            cache.add([item], [np.ones((2, 6))])
        cached = cache.get_vector(item)
        assert cached is not None and cached.shape == (0, 4)


@pytest.mark.parametrize("n_first", [1, 3])
@pytest.mark.parametrize("cache_backend", [NumpyCache, FaissCache, USearchCache])
def test_cache_reload_and_grow(
    tmp_path: Path, n_first: int, cache_backend: type[CacheBackendProtocol]
):
    if cache_backend is FaissCache:
        pytest.importorskip("faiss")
    if cache_backend is USearchCache:
        pytest.importorskip("usearch")

    items = [{"text": f"item {i}"} for i in range(n_first + 3)]
    vectors = np.random.default_rng(0).random((len(items), 4), dtype=np.float32)

    def open_cache() -> CacheBackendProtocol:
        cache = (
            NumpyCache(tmp_path, initial_vectors=1)
            if cache_backend is NumpyCache
            else cache_backend(tmp_path)
        )
        cache.load()
        return cache

    cache = open_cache()  # empty directory
    assert cache.get_vector(items[0]) is None
    cache.add(items[:n_first], vectors[:n_first])
    cache.save()
    cache.close()

    # Reopen and append without losing the previously cached vectors.
    cache = open_cache()
    cache.add(items[n_first:], vectors[n_first:])
    cache.save()
    cache.close()

    cache = open_cache()
    try:
        assert len(cache.hash_to_index) == len(items)
        for item, vector in zip(items, vectors, strict=True):
            np.testing.assert_array_equal(cache.get_vector(item), vector)
    finally:
        cache.close()


@pytest.mark.parametrize("cache_backend", [NumpyCache, FaissCache, USearchCache])
def test_cache_duplicate_items_in_batch(
    tmp_path: Path, cache_backend: type[CacheBackendProtocol]
):
    """Duplicate items in one batch must not shift the vectors of later items.

    Regression test for https://github.com/embeddings-benchmark/mteb/issues/5812
    """
    if cache_backend is FaissCache:
        pytest.importorskip("faiss")
    if cache_backend is USearchCache:
        pytest.importorskip("usearch")

    unique_items = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    unique_vectors = np.eye(3, dtype=np.float32)
    items = [unique_items[0], *unique_items]
    vectors = np.vstack([unique_vectors[0], unique_vectors])

    cache = cache_backend(tmp_path)
    cache.load()
    with warnings.catch_warnings():
        # NumpyCache warns when it overwrites a duplicate item
        warnings.simplefilter("ignore")
        cache.add(items, vectors)
    try:
        assert len(cache.hash_to_index) == len(unique_items)
        for item, vector in zip(unique_items, unique_vectors, strict=True):
            np.testing.assert_array_equal(cache.get_vector(item), vector)
        cache.save()
    finally:
        cache.close()

    cache = cache_backend(tmp_path)
    cache.load()
    try:
        for item, vector in zip(unique_items, unique_vectors, strict=True):
            np.testing.assert_array_equal(cache.get_vector(item), vector)
    finally:
        cache.close()


@pytest.mark.parametrize(
    ("task", "model"),
    [
        (
            MockMultiChoiceTask(),
            mteb.get_model("mteb/baseline-random-encoder"),
        ),  # ti2i
        (
            MockRetrievalTask(),
            mteb.get_model("mteb/baseline-random-encoder"),
        ),  # t2t
    ],
)
def test_wrapper_mock_tasks(task: AbsTask, model: EncoderProtocol, tmp_path: Path):
    cached_model = CachedEmbeddingWrapper(model, tmp_path)
    try:
        results = mteb.evaluate(cached_model, task, cache=None)
    finally:
        cached_model.close()

    assert results[0].task_name == task.metadata.name


@pytest.mark.parametrize("precache", [False, True], ids=["full-miss", "partial-hit"])
def test_image_text_pair_classification_cache(tmp_path: Path, precache: bool):
    class RecordingModel(DummyModel):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.encoded_rows: list[int] = []

        def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> Array:
            self.encoded_rows.append(len(inputs.dataset))
            return super().encode(inputs, **kwargs)

    task = MockImageTextPairClassificationTask()
    task.load_data()
    model = RecordingModel("image_text_test_model", revision=None)

    def evaluate(model: EncoderProtocol, run: str):
        prediction_folder = tmp_path / run
        [result] = mteb.evaluate(
            model, task, cache=None, prediction_folder=prediction_folder
        )
        predictions = json.loads(
            task._predictions_path(prediction_folder).read_text(encoding="utf-8")
        )
        return result.scores, predictions["default"]["test"]

    expected = evaluate(model, "uncached")
    cached_model = CachedEmbeddingWrapper(model, tmp_path / "embeddings")
    try:
        if precache:
            subset_task = MockImageTextPairClassificationTask()
            subset_task.load_data()
            subset_task.dataset["test"] = subset_task.dataset["test"].select([1])
            mteb.evaluate(cached_model, subset_task, cache=None)

        model.encoded_rows.clear()
        assert evaluate(cached_model, "first") == expected
        expected_rows = 1 if precache else 2
        assert model.encoded_rows == [expected_rows, expected_rows]

        model.encoded_rows.clear()
        assert evaluate(cached_model, "full-hit") == expected
        assert model.encoded_rows == []
    finally:
        cached_model.close()


def test_wrapper_does_not_keep_decoded_images(tmp_path: Path):
    """The decoded images of a large task don't fit in memory together."""
    batch_size = 2
    images = [
        PILImage.fromarray(np.full((4, 4, 3), i, dtype=np.uint8)) for i in range(5)
    ]
    dataset = Dataset.from_dict({"image": images}).cast_column("image", Image())
    model = DummyModel("image_test_model", revision=None)
    task_metadata = MockImageTextPairClassificationTask().metadata

    def encode(encoder: EncoderProtocol) -> Array:
        return encoder.encode(
            DataLoader(dataset, batch_size=batch_size, collate_fn=_custom_collate_fn),
            task_metadata=task_metadata,
            hf_split="test",
            hf_subset="default",
        )

    lookups: list[weakref.ref[PILImage.Image]] = []

    class ListCache(NumpyCache):
        def get_vector(self, item: dict[str, Any]) -> Array | None:
            lookups.append(weakref.ref(item["image"]))
            return super().get_vector(item)

        def add(self, item: list[dict[str, Any]], vectors: Array) -> None:
            assert isinstance(item, list)
            assert len(item) <= batch_size
            # The lookup loop may still hold its last row.
            assert all(ref() is None for ref in lookups[:-1])
            super().add(item, vectors)

    expected = encode(model)
    cached_model = CachedEmbeddingWrapper(model, tmp_path, ListCache)
    try:
        np.testing.assert_array_equal(encode(cached_model), expected)

        model.call_count = 0
        np.testing.assert_array_equal(encode(cached_model), expected)
        assert model.call_count == 0
    finally:
        cached_model.close()


def test_wrapper_caches_multimodal_items(tmp_path: Path):
    """Items combining text, audio, and video together are cached and reused.

    Exercises `hash_item` combining all three modalities into one cache key
    (`MockVideoAudioTextRetrievalVAT2T` queries carry video+audio+text on the
    same row), not just single-modality items.
    """
    task = MockVideoAudioTextRetrievalVAT2T()
    try:
        task.load_data()
    except ImportError as error:
        pytest.skip(f"modality dependencies are not installed: {error}")

    dummy_model = DummyModel("multimodal_test_model", revision=None)
    wrapped_model = CachedEmbeddingWrapper(dummy_model, tmp_path)
    try:
        mteb.evaluate(wrapped_model, task, cache=None)
        first_run_call_count = dummy_model.call_count
        assert first_run_call_count > 0

        # Every item was cached on the first run, so re-evaluating the same
        # task must not trigger any further encode() calls.
        mteb.evaluate(wrapped_model, task, cache=None)
        assert dummy_model.call_count == first_run_call_count
    finally:
        wrapped_model.close()


class DummySparseModel(RandomSparseEncoderBaseline):
    """Returns sparse COO tensors, like `SparseEncoderWrapper` does for retrieval tasks."""

    call_count = 0

    def __init__(self) -> None:
        super().__init__("sparse_test_model", revision=None)
        self.mteb_model_meta = mteb.get_model_meta(
            "mteb/baseline-random-sparse-encoder"
        )

    def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> Array:
        self.call_count += 1
        return super().encode(inputs, **kwargs)

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        assert embeddings1.is_sparse
        assert embeddings2.is_sparse
        return super().similarity(embeddings1, embeddings2)


class DummyEncodeOnlyMultiVectorModel:
    """Multi-vector model with only `_encode`, like PyLate models (no `similarity` or `corpus_chunk_size`)."""

    call_count = 0

    def __init__(self) -> None:
        self.mteb_model_meta = mteb.get_model_meta("mteb/baseline-random-colbert")

    def _encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> Array:
        self.call_count += 1
        return [
            torch.from_numpy(
                _key_to_multi_vector(hash_item({"text": text}), 2 + len(text) % 5, 8)
            ).float()
            for text in inputs.dataset["text"]
        ]


class DummyMultiVectorModel(
    DummyEncodeOnlyMultiVectorModel, MultiVectorSearchEncoderWrapper
):
    """Search-only model returning a variable number of token embeddings per input."""

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        return max_sim(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1: Array, embeddings2: Array) -> Array:
        return pairwise_max_sim(embeddings1, embeddings2)


def _cached_dense(path: Path) -> CachedEmbeddingWrapper:
    return CachedEmbeddingWrapper(DummyModel("dense_test_model", revision=None), path)


def _cached_sparse(path: Path) -> CachedEmbeddingWrapper:
    return CachedEmbeddingWrapper(DummySparseModel(), path, cache_backend=SparseCache)


def _cached_multi_vector(path: Path) -> CachedMultiVectorWrapper:
    return CachedMultiVectorWrapper(DummyMultiVectorModel(), path)


def _cached_encode_only_multi_vector(path: Path) -> CachedMultiVectorWrapper:
    return CachedMultiVectorWrapper(DummyEncodeOnlyMultiVectorModel(), path)  # type: ignore[arg-type]


def _sparse_vectors(n: int) -> torch.Tensor:
    dense = torch.from_numpy(np.random.default_rng(0).random((n, 10), dtype=np.float32))
    dense[dense < 0.7] = 0
    dense[0] = 0  # an all-zero row
    return dense.to_sparse()


def _multi_vectors(n: int) -> list[torch.Tensor]:
    # bfloat16, to check that cached embeddings keep the dtype they were added with
    return [torch.rand(i + 1, 4).to(torch.bfloat16) for i in range(n)]


@pytest.mark.parametrize(
    ("cache_backend", "vectors"),
    [
        (SparseCache, _sparse_vectors(6)),
        (SparseCache, _sparse_vectors(6).to_dense().numpy()),
        (MultiVectorCache, _multi_vectors(6)),
    ],
    ids=["sparse", "sparse-dense-input", "multi-vector"],
)
def test_ragged_cache_reload_and_grow(
    tmp_path: Path,
    cache_backend: type[SparseCache | MultiVectorCache],
    vectors: Array | list[torch.Tensor],
):
    items = [{"text": f"item {i}"} for i in range(len(vectors))]

    def open_cache() -> SparseCache | MultiVectorCache:
        cache = cache_backend(tmp_path, initial_rows=1)
        cache.load()
        return cache

    cache = open_cache()
    assert cache.get_vector(items[0]) is None
    cache.add(items, vectors)
    cache.save()
    cache.close()

    # Reopen and add again: cached items are skipped, nothing is lost
    cache = open_cache()
    cache.add(items, vectors)
    cache.save()
    cache.close()

    cache = open_cache()
    assert len(cache.hash_to_range) == len(items)
    for i, item in enumerate(items):
        cached, vector = cache.get_vector(item), vectors[i]
        # Cached vectors come back in the form they were added: sparse, dense or of the same dtype
        assert type(cached) is type(vector)
        torch.testing.assert_close(
            torch.as_tensor(cached).to_dense(), torch.as_tensor(vector).to_dense()
        )
    cache.close()


@pytest.mark.parametrize(
    ("cache_backend", "vectors", "other_vectors", "error"),
    [
        (
            SparseCache,
            _sparse_vectors(1),
            _sparse_vectors(1).to_dense().numpy(),
            "stores sparse vectors",
        ),
        (SparseCache, np.ones((1, 4)), np.ones((1, 6)), "dimension 4"),
        (MultiVectorCache, [np.ones((2, 4))], [np.ones((2, 6))], r"\(num_tokens, 4\)"),
    ],
    ids=["sparse-kind", "sparse-dimension", "multi-vector-dimension"],
)
def test_ragged_cache_rejects_incompatible_vectors(
    tmp_path: Path,
    cache_backend: type[SparseCache | MultiVectorCache],
    vectors: Array | list[np.ndarray],
    other_vectors: Array | list[np.ndarray],
    error: str,
):
    cache = cache_backend(tmp_path)
    cache.add([{"text": "a"}], vectors)
    with pytest.raises(ValueError, match=error):
        cache.add([{"text": "b"}], other_vectors)
    assert {"text": "b"} not in cache
    cache.close()


@pytest.mark.parametrize(
    ("cache_backend", "vectors"),
    [
        (SparseCache, np.array([[1, 0], [0, 2]], dtype=np.float32)),
        (MultiVectorCache, np.array([[[1, 2]], [[3, 4]]], dtype=np.float32)),
    ],
)
def test_ragged_cache_after_interrupted_save(
    tmp_path: Path,
    cache_backend: type[SparseCache | MultiVectorCache],
    vectors: np.ndarray,
) -> None:
    first, second = {"text": "first"}, {"text": "second"}
    with closing(cache_backend(tmp_path)) as cache:
        cache.add([first], vectors[:1])
        cache.save()
        with cache.index_file.open("ab") as f:
            f.write(b'["partial", 1,')

    with closing(cache_backend(tmp_path)) as cache:
        cache.load()
        cache.add([second], vectors[1:])
        cache.save()
        cache.load()
        np.testing.assert_array_equal(cache.get_vector(first), vectors[0])
        np.testing.assert_array_equal(cache.get_vector(second), vectors[1])


@pytest.mark.parametrize(
    "entry",
    [b'["broken\xc3', b'["broken\xc3\n', b'["broken"\n', b'["unterminated", 0, 1]'],
)
def test_ragged_cache_interrupted_first_save(tmp_path: Path, entry: bytes) -> None:
    item = {"text": "first"}
    vector = np.array([[1, 0, 2]], dtype=np.float32)
    with closing(SparseCache(tmp_path)) as cache:
        cache.add([item], vector)
        cache.save()
        cache.index_file.write_bytes(entry)

    with closing(SparseCache(tmp_path)) as cache:
        cache.load()
        assert cache.hash_to_range == {}
        assert cache.index_file.read_bytes() == b""
        cache.add([item], vector)
        cache.save()
        cache.load()
        np.testing.assert_array_equal(cache.get_vector(item), vector[0])


def test_ragged_cache_rejects_mid_file_corruption(tmp_path: Path) -> None:
    with closing(SparseCache(tmp_path)) as cache:
        cache.save()
        cache.index_file.write_bytes(b'["corrupt"\n["valid", 0, 0]\n')
        with pytest.raises(json.JSONDecodeError):
            cache.load()


def test_ragged_cache_writes_metadata_before_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A save interrupted while writing the metadata leaves no index entries pointing at unsaved rows."""
    cache = MultiVectorCache(tmp_path)
    cache.add([{"text": "a"}], [np.ones((2, 4))])
    monkeypatch.setattr(json, "dump", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        cache.save()
    assert not cache.index_file.exists()
    cache.close()


@pytest.mark.parametrize(
    "make_cached_model",
    [_cached_sparse, _cached_multi_vector],
    ids=["sparse", "multi-vector"],
)
def test_wrapper_combines_cached_and_new_vectors(
    tmp_path: Path,
    make_cached_model: Callable[
        [Path], CachedEmbeddingWrapper | CachedMultiVectorWrapper
    ],
):
    """A partly cached batch returns the cached and newly encoded vectors in input order."""
    texts = [f"text number {i}" for i in range(6)]

    def encode(model: object, batch: list[str]) -> Array:
        encode_fn = model.encode if hasattr(model, "encode") else model._encode
        return encode_fn(
            DataLoader(Dataset.from_dict({"text": batch})),
            task_metadata=MockRetrievalTask().metadata,
            hf_split="test",
            hf_subset="default",
        )

    cached_model = make_cached_model(tmp_path)
    try:
        expected = encode(cached_model._model, texts)
        encode(cached_model, texts[1::2])
        partly_cached = encode(cached_model, texts)
        fully_cached = encode(cached_model, texts)
    finally:
        cached_model.close()

    for result in (partly_cached, fully_cached):
        assert type(result) is type(expected)
        if isinstance(result, torch.Tensor) and result.is_sparse:
            assert result.is_coalesced()
        for i in range(len(texts)):
            vector, expected_vector = result[i], expected[i]
            # Cached vectors have the same type as newly encoded ones, so they can be mixed
            assert type(vector) is type(expected_vector)
            torch.testing.assert_close(
                torch.as_tensor(vector).to_dense(),
                torch.as_tensor(expected_vector).to_dense(),
            )


@pytest.mark.parametrize(
    ("make_model", "make_cached_model", "task"),
    [
        (
            lambda: DummyModel("dense_test_model", revision=None),
            _cached_dense,
            MockRetrievalTask(),
        ),
        (DummySparseModel, _cached_sparse, MockRetrievalTask()),
        (DummyMultiVectorModel, _cached_multi_vector, MockRetrievalTask()),
        (DummyMultiVectorModel, _cached_multi_vector, MockRerankingTask()),
        # Models with only `_encode`, like PyLate models, are searched with MaxSim
        (DummyMultiVectorModel, _cached_encode_only_multi_vector, MockRetrievalTask()),
        (DummyMultiVectorModel, _cached_encode_only_multi_vector, MockRerankingTask()),
    ],
    ids=[
        "dense",
        "sparse",
        "multi-vector-retrieval",
        "multi-vector-reranking",
        "encode-only-multi-vector-retrieval",
        "encode-only-multi-vector-reranking",
    ],
)
def test_wrapper_matches_uncached_scores(
    tmp_path: Path,
    make_model: Callable[[], Any],
    make_cached_model: Callable[
        [Path], CachedEmbeddingWrapper | CachedMultiVectorWrapper
    ],
    task: AbsTask,
):
    """Cached runs score like uncached ones (e.g. corpus titles aren't joined twice) and reuse the cache."""
    uncached = mteb.evaluate(make_model(), task, cache=None)

    cached_model = make_cached_model(tmp_path)
    try:
        first = mteb.evaluate(cached_model, task, cache=None)
        first_run_call_count = cached_model._model.call_count
        second = mteb.evaluate(cached_model, task, cache=None)
        assert cached_model._model.call_count == first_run_call_count
        assert uncached[0].scores == first[0].scores == second[0].scores
    finally:
        cached_model.close()


class TensorReturningCache(NumpyCache):
    """Custom backend returning dense tensors rather than numpy arrays."""

    def get_vector(self, item: dict[str, Any]) -> torch.Tensor | None:
        vector = super().get_vector(item)
        return None if vector is None else torch.tensor(np.array(vector))


def test_wrapper_combines_tensors_from_custom_backend(tmp_path: Path):
    model = DummyModel("dense_test_model", revision=None)
    wrapper = CachedEmbeddingWrapper(model, tmp_path, TensorReturningCache)
    kwargs = {
        "task_metadata": MockRetrievalTask().metadata,
        "hf_split": "test",
        "hf_subset": "default",
    }
    inputs = DataLoader(Dataset.from_dict({"text": ["blue", "red", "amber"]}))
    try:
        wrapper.encode(DataLoader(Dataset.from_dict({"text": ["red"]})), **kwargs)
        np.testing.assert_allclose(
            wrapper.encode(inputs, **kwargs), model.encode(inputs, **kwargs)
        )
    finally:
        wrapper.close()


def test_multi_vector_wrapper_returns_tensors_for_numpy_models(tmp_path: Path):
    """Models returning numpy arrays get tensors, whether or not they were cached."""

    class NumpyMultiVectorModel(DummyEncodeOnlyMultiVectorModel):
        def _encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> Array:
            return [vector.numpy() for vector in super()._encode(inputs, **kwargs)]

    wrapper = CachedMultiVectorWrapper(NumpyMultiVectorModel(), tmp_path)  # type: ignore[arg-type]
    kwargs = {
        "task_metadata": MockRetrievalTask().metadata,
        "hf_split": "test",
        "hf_subset": "default",
    }
    inputs = DataLoader(Dataset.from_dict({"text": ["blue", "red", "amber"]}))
    try:
        wrapper._encode(DataLoader(Dataset.from_dict({"text": ["red"]})), **kwargs)
        for result in (
            wrapper._encode(inputs, **kwargs),
            wrapper._encode(inputs, **kwargs),
        ):
            assert all(isinstance(vector, torch.Tensor) for vector in result)
    finally:
        wrapper.close()


def test_cached_embedding_wrapper_rejects_multi_vector_model(tmp_path: Path):
    with pytest.raises(ValueError, match="CachedMultiVectorWrapper"):
        CachedEmbeddingWrapper(DummyEncodeOnlyMultiVectorModel(), tmp_path)  # type: ignore[arg-type]


def test_usearch_cache_duplicate_items_keep_vectors_aligned(tmp_path: Path):
    pytest.importorskip("usearch")

    items = [{"text": "a"}, {"text": "a"}, {"text": "b"}]
    vectors = np.random.default_rng(0).random((3, 4), dtype=np.float32)

    cache = USearchCache(tmp_path)
    cache.add(items, vectors)
    cache.save()
    cache.close()

    cache = USearchCache(tmp_path)
    np.testing.assert_allclose(cache.get_vector({"text": "a"}), vectors[0])
    np.testing.assert_allclose(cache.get_vector({"text": "b"}), vectors[2])
    assert cache.get_vector({"text": "c"}) is None
    with pytest.raises(ValueError, match="dimension"):
        cache.add([{"text": "d"}], np.zeros((1, 5), dtype=np.float32))
