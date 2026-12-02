from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
from mteb._create_dataloaders import create_dataloader
from mteb.abstasks import AbsTask
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.mocks.mock_tasks import (
    MockMultiChoiceTask,
    MockRetrievalTask,
    MockVideoAudioTextRetrievalVAT2T,
)
from mteb.models.cache_wrappers.cache_backend_protocol import CacheBackendProtocol
from mteb.models.cache_wrappers.cache_backends.faiss_cache import FaissCache
from mteb.models.cache_wrappers.cache_backends.numpy_cache import NumpyCache
from mteb.models.cache_wrappers.cache_wrapper import CachedEmbeddingWrapper
from mteb.models.model_implementations.random_baseline import RandomEncoderBaseline
from mteb.models.models_protocols import EncoderProtocol
from mteb.types import PromptType

if TYPE_CHECKING:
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


@pytest.mark.parametrize(
    ("prompt_type", "rows"),
    [
        (
            PromptType.query,
            {"id": ["q"], "text": ["question"], "instruction": ["instruction"]},
        ),
        (PromptType.document, {"id": ["d"], "title": ["title"], "text": ["body"]}),
    ],
)
def test_cached_encoding_uses_prepared_retrieval_text(
    tmp_path: Path, prompt_type: PromptType, rows: dict[str, list[str]]
) -> None:
    task_metadata = TaskMetadata(
        name="DummyRetrieval",
        description="Dummy retrieval task",
        dataset={"path": "test", "revision": "test"},
        type="Retrieval",
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
    )
    inputs = create_dataloader(
        Dataset.from_dict(rows), task_metadata=task_metadata, prompt_type=prompt_type
    )
    model = RandomEncoderBaseline("test_model", revision=None)
    expected = model.encode(
        inputs,
        task_metadata=task_metadata,
        hf_split="test",
        hf_subset="default",
        prompt_type=prompt_type,
    )

    wrapper = CachedEmbeddingWrapper(model, tmp_path)
    try:
        actual = wrapper.encode(
            inputs,
            task_metadata=task_metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=prompt_type,
        )
        np.testing.assert_array_equal(actual, expected)
    finally:
        wrapper.close()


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

        if cache_backend is NumpyCache:
            # Verify that cache files were created
            assert (cache_dir / first_task_metadata.name / "vectors.npy").exists()
            assert (cache_dir / first_task_metadata.name / "index.json").exists()
            assert (cache_dir / second_task_metadata.name / "vectors.npy").exists()
            assert (cache_dir / second_task_metadata.name / "index.json").exists()
        else:
            assert (cache_dir / first_task_metadata.name / "index.json").exists()
            assert (cache_dir / first_task_metadata.name / "vectors.faiss").exists()
            assert (cache_dir / second_task_metadata.name / "index.json").exists()
            assert (cache_dir / second_task_metadata.name / "vectors.faiss").exists()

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

    def test_cache_isolated_by_experiment(self, cache_dir: Path):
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
            int8_embeddings = cached_encode(precision="int8")
            cached_default = cached_encode()
            cached_int8 = cached_encode(precision="int8")
        finally:
            wrapped_model.close()

        # the int8 run re-encoded instead of reusing the default cache entry
        assert model.call_count == 2
        np.testing.assert_allclose(cached_default, default_embeddings)
        np.testing.assert_allclose(cached_int8, int8_embeddings)
        assert (cache_dir / task_metadata.name / "vectors.npy").exists()
        assert (
            cache_dir
            / task_metadata.name
            / "experiments"
            / "output_dtypes_int8"
            / "vectors.npy"
        ).exists()


@pytest.mark.parametrize("n_first", [1, 3])
@pytest.mark.parametrize("cache_backend", [NumpyCache, FaissCache])
def test_cache_reload_and_grow(
    tmp_path: Path, n_first: int, cache_backend: type[CacheBackendProtocol]
):
    if cache_backend is FaissCache:
        pytest.importorskip("faiss")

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


@pytest.mark.parametrize("cache_backend", [NumpyCache, FaissCache])
def test_cache_duplicate_items_in_batch(
    tmp_path: Path, cache_backend: type[CacheBackendProtocol]
):
    """Duplicate items in one batch must not shift the vectors of later items.

    Regression test for https://github.com/embeddings-benchmark/mteb/issues/5812
    """
    if cache_backend is FaissCache:
        pytest.importorskip("faiss")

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
