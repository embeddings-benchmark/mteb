from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import Dataset
from packaging.version import Version
from torch.utils.data import DataLoader

import mteb
from mteb import AbsTask, EncoderProtocol, TaskMetadata
from mteb.mocks import MOCK_TASK_TEST_GRID_MONOLINGUAL
from mteb.models import CachedEmbeddingWrapper, CompressionWrapper
from mteb.similarity_functions import cos_sim, dot_score
from mteb.types import OutputDType
from tests.mock_models import RandomMultiVectorEncoder

task_metadata = TaskMetadata(
    name="DummyTask",
    description="Dummy task metadata",
    dataset={"path": "test", "revision": "test"},
    type="Retrieval",
    eval_langs=["eng-Latn"],
    main_score="ndcg_at_10",
)

# Simulate data
task_texts = DataLoader(
    Dataset.from_dict(
        {
            "text": [
                "What is the effect of vitamin C on common cold?",
                "How does exercise affect cardiovascular health?",
            ]
        }
    )
)


@pytest.mark.parametrize(
    "level",
    [
        OutputDType.FLOAT8_E4M3FNUZ,
        OutputDType.FLOAT8_E5M2,
        OutputDType.FLOAT8_E5M2FNUZ,
        OutputDType.FLOAT8_E8M0FNU,
        OutputDType.FLOAT8_E4M3FN,
        OutputDType.FLOAT16,
    ],
)
def test_float_compression(level: OutputDType):
    if Version(torch.__version__) < Version("2.10.0"):
        pytest.skip("PyTorch <2.10 don't support extended float types")
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = CompressionWrapper(model, level)
    embeddings = wrapper.encode(
        task_texts,
        task_metadata=task_metadata,
        hf_split="test",
        hf_subset="test",
    )
    assert embeddings.dtype == torch.float16


def test_bf16_compression():
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = CompressionWrapper(model, OutputDType.BF16)
    embeddings = wrapper.encode(
        task_texts,
        task_metadata=task_metadata,
        hf_split="test",
        hf_subset="test",
    )
    # Cast to bf16, then back to float32 using PyTorch as numpy doesn't support bf16
    assert embeddings.dtype == torch.float32


@pytest.mark.parametrize(
    "level",
    [OutputDType.INT8, OutputDType.UINT8, OutputDType.INT4, OutputDType.UINT4],
)
def test_integer_compression_single_input(level: OutputDType):
    model = mteb.get_model("mteb/baseline-random-encoder", dtype=np.float64)
    wrapper = CompressionWrapper(model, level, (0.25, 0.75))
    inputs = DataLoader(Dataset.from_dict({"text": ["hello world"]}))

    with pytest.warns(UserWarning, match="Parameters are likely unstable"):
        embeddings = wrapper.encode(
            inputs,
            task_metadata=task_metadata,
            hf_split="test",
            hf_subset="test",
        )

    assert embeddings.dtype == torch.float32
    assert torch.isfinite(embeddings).all()


@pytest.mark.parametrize(
    "level",
    [OutputDType.INT8, OutputDType.UINT8, OutputDType.INT4, OutputDType.UINT4],
)
def test_integer_compression_constant_dimension(level: OutputDType):
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = CompressionWrapper(model, level)
    embeddings = torch.tensor([[0.0, 0.5], [1.0, 0.5]])

    with pytest.warns(UserWarning, match="Parameters are likely unstable"):
        quantized = wrapper._quantize_embeddings(embeddings)

    assert torch.isfinite(quantized[:, 1]).all()


@pytest.mark.parametrize(
    ("level", "bits"),
    [
        (OutputDType.INT8, 8),
        (OutputDType.UINT8, 8),
        (OutputDType.INT4, 4),
        (OutputDType.UINT4, 4),
    ],
)
def test_integer_compression_keeps_embedding_scale(level: OutputDType, bits: int):
    """Each call uses its own thresholds, so results must be comparable across calls."""
    wrapper = CompressionWrapper(mteb.get_model("mteb/baseline-random-encoder"), level)
    rng = torch.Generator().manual_seed(0)
    # an offset and a different spread per dimension, as in real embeddings
    embeddings = torch.randn(1000, 8, generator=rng) * torch.arange(1, 9) + 3

    quantized = wrapper._quantize_embeddings(embeddings)

    value_range = embeddings.max(dim=0).values - embeddings.min(dim=0).values
    half_step = value_range / (2**bits - 1) / 2
    assert ((quantized - embeddings).abs() <= half_step + 1e-4).all()
    assert all(len(dim.unique()) <= 2**bits for dim in quantized.T)


@pytest.mark.parametrize(
    "level",
    [OutputDType.INT8, OutputDType.UINT8, OutputDType.INT4, OutputDType.UINT4],
)
def test_integer_compression_single_input_is_unchanged(level: OutputDType):
    """The last corpus chunk can hold one document, which must stay searchable."""
    wrapper = CompressionWrapper(mteb.get_model("mteb/baseline-random-encoder"), level)
    embeddings = torch.tensor([[0.3, -0.2, 0.9]])

    quantized = wrapper._quantize_embeddings(embeddings)

    torch.testing.assert_close(quantized, embeddings)


def test_binary_compression_scores_follow_hamming_distance():
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = CompressionWrapper(model, OutputDType.BINARY)
    embeddings = torch.tensor([[0.3, -0.2], [-0.1, -0.4], [-0.2, 0.5]])
    bits = (embeddings > 0).float()
    hamming = torch.cdist(bits, bits, p=0)
    quantized = wrapper._quantize_embeddings(embeddings)

    torch.testing.assert_close(dot_score(quantized, quantized), 2 - 2 * hamming)
    torch.testing.assert_close(cos_sim(quantized, quantized), 1 - hamming)


def test_binary_compression_max_sim_ignores_padding():
    baseline = mteb.get_model("mteb/baseline-random-colbert", num_tokens=(3, 12))
    model = RandomMultiVectorEncoder(baseline)
    assert isinstance(model, EncoderProtocol)
    wrapper = CompressionWrapper(model, OutputDType.BINARY)
    inputs = DataLoader(Dataset.from_dict({"text": ["a", "b", "c", "d", "e"]}))
    docs = wrapper.encode(
        inputs, task_metadata=task_metadata, hf_split="test", hf_subset="test"
    )
    assert isinstance(docs, list)
    assert len({len(doc) for doc in docs}) > 1
    padded = wrapper._quantize_embeddings(
        torch.nn.utils.rnn.pad_sequence(docs, batch_first=True)
    )
    expected = torch.tensor([-doc.numel() for doc in docs], dtype=torch.float32)
    torch.testing.assert_close(
        wrapper.similarity([-d for d in docs], docs).diagonal(), expected
    )
    torch.testing.assert_close(wrapper.similarity(-padded, padded).diagonal(), expected)
    torch.testing.assert_close(wrapper.similarity_pairwise(-padded, padded), expected)


@pytest.mark.parametrize("margins", [(-0.1, 0.7), (0.1, 1.3), (0.2, 0.1)])
def test_invalid_clipping_margin(margins: tuple[float, float]):
    model = mteb.get_model("mteb/baseline-random-encoder")
    with pytest.raises(ValueError, match="Clipping margin must be between 0 and 1"):
        CompressionWrapper(model, OutputDType.INT8, margins)


def test_compression_rejects_stacking():
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = CompressionWrapper(model, OutputDType.BINARY)
    with pytest.raises(ValueError, match="already compressed"):
        CompressionWrapper(wrapper, OutputDType.INT8)


@pytest.mark.parametrize("second_margin", [None, (0.2, 0.8)])
def test_compression_metadata_isolated(
    tmp_path: Path, second_margin: tuple[float, float] | None
):
    model = mteb.get_model("mteb/baseline-random-encoder", embed_dim=10)
    original_meta = model.mteb_model_meta
    cache = mteb.ResultCache(tmp_path)
    original_path = cache.get_task_result_path(task_metadata.name, original_meta)

    first = CompressionWrapper(model, OutputDType.INT8, (0.1, 0.9))
    second = CompressionWrapper(model, OutputDType.UINT4, second_margin)

    assert model.mteb_model_meta is original_meta
    assert original_meta.output_dtypes == OutputDType.FLOAT32
    assert original_meta.experiment_kwargs == {"embed_dim": 10}
    assert (
        cache.get_task_result_path(task_metadata.name, original_meta) == original_path
    )

    assert first.mteb_model_meta.output_dtypes == [OutputDType.INT8]
    assert first.mteb_model_meta.experiment_kwargs == {
        "embed_dim": 10,
        "output_dtypes": "int8",
        "clipping_margin": [0.1, 0.9],
    }
    expected_second: dict[str, int | str | list[float]] = {
        "embed_dim": 10,
        "output_dtypes": "uint4",
    }
    if second_margin is not None:
        expected_second["clipping_margin"] = list(second_margin)
    assert second.mteb_model_meta.output_dtypes == [OutputDType.UINT4]
    assert second.mteb_model_meta.experiment_kwargs == expected_second

    first_path = cache.get_task_result_path(task_metadata.name, first.mteb_model_meta)
    second_path = cache.get_task_result_path(task_metadata.name, second.mteb_model_meta)
    assert len({original_path, first_path, second_path}) == 3


def test_compression_wraps_cached_encoder(tmp_path: Path):
    model = mteb.get_model("mteb/baseline-random-encoder")
    cached_model = CachedEmbeddingWrapper(model, tmp_path)
    original_meta = cached_model.mteb_model_meta

    wrapper = CompressionWrapper(cached_model, OutputDType.INT8)

    assert cached_model.mteb_model_meta is original_meta
    assert wrapper.mteb_model_meta.name == original_meta.name
    assert wrapper.mteb_model_meta.revision == original_meta.revision
    assert wrapper.mteb_model_meta.output_dtypes == [OutputDType.INT8]
    assert wrapper.mteb_model_meta.experiment_kwargs == {"output_dtypes": "int8"}


@pytest.mark.parametrize(
    ("dtype", "device", "expected_dtype"),
    [
        (torch.float16, "cpu", torch.float32),
        (torch.bfloat16, "cpu", torch.float32),
        (torch.float32, "cpu", torch.float32),
        (torch.float64, "cpu", torch.float64),
        pytest.param(
            torch.float32,
            "cuda",
            torch.float32,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_integer_compression_clipping(dtype, device, expected_dtype):
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = CompressionWrapper(model, OutputDType.UINT8, (0.25, 0.75))
    embeddings = torch.tensor(
        [[-200.0], [0.0], [127.0], [255.0], [500.0]], dtype=dtype, device=device
    )
    with pytest.warns(UserWarning, match="Parameters are likely unstable"):
        quantized = wrapper._quantize_embeddings(embeddings)

    expected = torch.tensor(
        [[0], [0], [127], [255], [255]], dtype=expected_dtype, device=device
    )
    torch.testing.assert_close(quantized, expected, rtol=0, atol=0)


@pytest.mark.parametrize("task", MOCK_TASK_TEST_GRID_MONOLINGUAL)
@pytest.mark.parametrize(
    "model",
    [
        mteb.get_model("mteb/baseline-random-encoder"),
        mteb.get_model(
            "mteb/baseline-random-encoder",
            array_framework="torch",
            dtype=torch.float32,
        ),
        mteb.get_model(
            "mteb/baseline-random-encoder",
            array_framework="torch",
            dtype=torch.float16,
        ),
    ],
)
def test_encoder_dtype_on_task(task: AbsTask, model: EncoderProtocol):
    wrapper = CompressionWrapper(model, OutputDType.BINARY)
    mteb.evaluate(wrapper, task, cache=None)
