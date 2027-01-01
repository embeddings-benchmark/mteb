"""test that mteb.evaluate integrates with SentenceTransformers"""

from __future__ import annotations

import logging

import pytest
import sentence_transformers
import sklearn
from packaging.version import Version
from sentence_transformers import CrossEncoder, SentenceTransformer

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks import (
    LegacyMockClusteringFastTask,
    MockBitextMiningTask,
    MockClassificationTask,
    MockClusteringTask,
    MockInstructionReranking,
    MockInstructionRetrieval,
    MockMultilabelClassification,
    MockMultilingualBitextMiningTask,
    MockMultilingualClassificationTask,
    MockMultilingualClusteringFastTask,
    MockMultilingualClusteringTask,
    MockMultilingualInstructionReranking,
    MockMultilingualInstructionRetrieval,
    MockMultilingualMultilabelClassification,
    MockMultilingualPairClassificationTask,
    MockMultilingualParallelBitextMiningTask,
    MockMultilingualRerankingTask,
    MockMultilingualRetrievalTask,
    MockMultilingualSTSTask,
    MockMultilingualSummarizationTask,
    MockPairClassificationTask,
    MockRegressionTask,
    MockRerankingTask,
    MockRetrievalDialogTask,
    MockRetrievalTask,
    MockSTSTask,
    MockSummarizationTask,
    MockTextZeroShotClassificationTask,
)
from mteb.models import ModelMeta
from mteb.models.sentence_transformer_wrapper import (
    SENTENCE_TRANSFORMERS_MULTI_VECTOR_VERSION,
    SENTENCE_TRANSFORMERS_QUERY_ENCODE_VERSION,
)
from tests.test_integrations._model_info import ModelInfo, assert_final_score

logging.basicConfig(level=logging.INFO)


def _load_sentence_transformer(name: str) -> SentenceTransformer:
    model = SentenceTransformer(name)
    # Prior to https://github.com/embeddings-benchmark/mteb/pull/3079 the
    # SentenceTransformerWrapper would set the model's prompts to None because
    # the mock tasks are not in the MTEB task registry. The linked PR changes
    # this behavior and keeps the prompts as configured by the model, so this
    # test clears the prompts explicitly to preserve the legacy behavior and
    # focus the test on the tasks instead of the prompts. Using an empty dict
    # instead of None avoids a TypeError in SentenceTransformers 5.0.0+.
    model.prompts = {}
    return model


SENTENCE_TRANSFORMER_MODEL = ModelInfo(
    name="average_word_embeddings_levy_dependency",
    loader=_load_sentence_transformer,
    expected_scores={
        MockMultilingualBitextMiningTask: 0.5,
        MockMultilingualParallelBitextMiningTask: 0.5,
        MockMultilingualClassificationTask: 0.5,
        MockMultilingualClusteringTask: 0.0,
        MockMultilingualClusteringFastTask: 0.0,
        MockMultilingualPairClassificationTask: 1.0,
        MockMultilingualRerankingTask: 0.75,
        MockMultilingualRetrievalTask: 0.81546,
        MockMultilingualSTSTask: 1.0,
        MockMultilingualMultilabelClassification: 1.0,
        MockMultilingualSummarizationTask: float("nan"),
        MockMultilingualInstructionRetrieval: 0.81546,
        MockMultilingualInstructionReranking: 0.81546,
        MockBitextMiningTask: 0.5,
        MockClassificationTask: 0.5,
        MockRegressionTask: float("nan"),
        MockClusteringTask: 0.0,
        LegacyMockClusteringFastTask: 0.0,
        MockPairClassificationTask: 1.0,
        MockRerankingTask: 0.75,
        MockRetrievalTask: 0.81546,
        MockSTSTask: 1.0,
        MockMultilabelClassification: 1.0,
        MockSummarizationTask: float("nan"),
        MockInstructionRetrieval: 0.81546,
        MockInstructionReranking: 0.81546,
        MockRetrievalDialogTask: 0.81546,
        MockTextZeroShotClassificationTask: 0.5,
    },
)
CROSS_ENCODER_MODEL = ModelInfo(
    name="cross-encoder/ms-marco-TinyBERT-L2-v2",
    loader=CrossEncoder,
    expected_scores={
        MockRerankingTask: 0.5,
        MockInstructionReranking: 0.63093,
    },
)


def _skip_unsupported(min_version: str, feature: str) -> list[pytest.ParameterSet]:
    """A single parametrize case that skips with a clear reason instead of running."""
    return [
        pytest.param(
            None,
            None,
            None,
            marks=pytest.mark.skip(
                reason=f"sentence-transformers >= {min_version} is required for {feature}"
            ),
            id=f"unsupported-sentence-transformers-{feature}",
        )
    ]


if (
    Version(sentence_transformers.__version__).release
    >= Version(SENTENCE_TRANSFORMERS_QUERY_ENCODE_VERSION).release
):
    from sentence_transformers.sparse_encoder import SparseEncoder

    SPARSE_ENCODER_MODEL = ModelInfo(
        name="sparse-encoder/splade-camembert-base-v2",
        loader=SparseEncoder,
        expected_scores={
            MockMultilingualBitextMiningTask: 0.5,
            MockMultilingualParallelBitextMiningTask: 0.5,
            MockMultilingualClassificationTask: 0.5,
            MockMultilingualClusteringTask: 0.7336804366512111,
            MockMultilingualClusteringFastTask: 1.0,
            MockMultilingualPairClassificationTask: 1.0,
            MockMultilingualRerankingTask: 0.75,
            MockMultilingualRetrievalTask: 0.81546,
            MockMultilingualSTSTask: 1.0,
            MockMultilingualMultilabelClassification: 1.0,
            MockMultilingualSummarizationTask: 0.0,
            MockMultilingualInstructionRetrieval: 0.81546,
            MockMultilingualInstructionReranking: 0.81546,
            MockBitextMiningTask: 0.5,
            MockClassificationTask: 0.5,
            MockRegressionTask: 1.0,
            MockClusteringTask: 0.7336804366512111,
            LegacyMockClusteringFastTask: 1.0,
            MockPairClassificationTask: 1.0,
            MockRerankingTask: 0.75,
            MockRetrievalTask: 0.81546,
            MockSTSTask: 1.0,
            MockMultilabelClassification: 1.0,
            MockSummarizationTask: 0.0,
            MockInstructionRetrieval: 0.81546,
            MockInstructionReranking: 0.81546,
            MockRetrievalDialogTask: 1.0,
            MockTextZeroShotClassificationTask: 1.0,
        },
    )
    # The minimum supported scikit-learn releases produce different deterministic
    # KMeans assignments than 1.8+ for the same fixed embeddings and random state, see
    # test_integration_with_datasets.py.
    if Version(sklearn.__version__) < Version("1.8.0"):
        SPARSE_ENCODER_MODEL.expected_scores.update(
            {
                MockMultilingualClusteringTask: 1.0,
                MockClusteringTask: 1.0,
            }
        )
else:
    SPARSE_ENCODER_MODEL = _skip_unsupported(
        SENTENCE_TRANSFORMERS_QUERY_ENCODE_VERSION, "SparseEncoder"
    )


if (
    Version(sentence_transformers.__version__).release
    >= Version(SENTENCE_TRANSFORMERS_MULTI_VECTOR_VERSION).release
):
    from sentence_transformers import MultiVectorEncoder

    def _load_multi_vector_encoder(name: str) -> MultiVectorEncoder:
        return MultiVectorEncoder(
            name, revision="6bb4488a7a1f1769f7a69fa1ff0c74c6a7b98cbd"
        )

    MULTI_VECTOR_ENCODER_MODEL = ModelInfo(
        name="lightonai/LateOn",
        loader=_load_multi_vector_encoder,
        expected_scores={
            MockRetrievalTask: 0.81546,
            MockRerankingTask: 0.75,
            MockInstructionReranking: 0.81546,
        },
    )
else:
    MULTI_VECTOR_ENCODER_MODEL = _skip_unsupported(
        SENTENCE_TRANSFORMERS_MULTI_VECTOR_VERSION, "MultiVectorEncoder"
    )


@pytest.mark.parametrize(
    ("model", "task", "expected_score"), SENTENCE_TRANSFORMER_MODEL
)
def test_sentence_transformer_integration(
    model: mteb.EncoderProtocol, task: AbsTask, expected_score: float
):
    """Test that a task can be fetched and produces the expected final score."""
    assert_final_score(model, task, expected_score)


@pytest.mark.parametrize(("model", "task", "expected_score"), CROSS_ENCODER_MODEL)
def test_sentence_transformer_integration_cross_encoder(
    model: mteb.EncoderProtocol, task: AbsTask, expected_score: float
):
    """Test that a task can be fetched and produces the expected final score."""
    assert_final_score(model, task, expected_score)


@pytest.mark.parametrize(("model", "task", "expected_score"), SPARSE_ENCODER_MODEL)
def test_sentence_transformer_integration_sparse_encoder(
    model: mteb.EncoderProtocol, task: AbsTask, expected_score: float
):
    assert_final_score(model, task, expected_score)


@pytest.mark.parametrize(
    ("model", "task", "expected_score"), MULTI_VECTOR_ENCODER_MODEL
)
def test_sentence_transformer_integration_multi_vector_encoder(
    model: mteb.EncoderProtocol, task: AbsTask, expected_score: float
):
    assert_final_score(model, task, expected_score)


def test_model_meta_load_sentence_transformer_metadata_from_model():
    # used also in test CLI
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    meta = ModelMeta.from_sentence_transformer_model(model)

    assert meta.name == "sentence-transformers/all-MiniLM-L6-v2"
    assert meta.revision is not None
    assert meta.max_tokens == 256
    assert meta.embed_dim == 384
    if Version(sentence_transformers.__version__) >= Version("4.0.0"):
        assert meta.similarity_fn_name is not None
        assert meta.similarity_fn_name.value == "cosine"


def test_model_meta_from_sentence_transformer_model_fetch_from_hf():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    meta = ModelMeta.from_sentence_transformer_model(model, fetch_from_hf=True)

    assert meta.n_parameters == 22713728
    assert meta.release_date == "2021-08-30"


@pytest.mark.parametrize("model_name", ["sentence-transformers/all-MiniLM-L6-v2"])
def test_model_meta_sentence_transformer_from_hub(model_name: str):
    meta = ModelMeta.from_hub(model_name)

    assert meta.name == "sentence-transformers/all-MiniLM-L6-v2"
    assert meta.revision is not None
    assert meta.release_date == "2021-08-30"
    assert meta.n_parameters == 22713728
    assert meta.memory_usage_mb == 87
    assert meta.embed_dim == 384
    assert meta.license == "apache-2.0"
    assert meta.similarity_fn_name is not None
    assert meta.similarity_fn_name.value == "cosine"
    assert meta.max_tokens == 512


@pytest.mark.parametrize("model_name", ["cross-encoder/ms-marco-TinyBERT-L2-v2"])
def test_cross_encoder_model_meta(model_name: str):
    model = CrossEncoder(model_name)
    meta = ModelMeta.from_cross_encoder(model)

    assert meta.name == "cross-encoder/ms-marco-TinyBERT-L2-v2"
    assert meta.revision is not None
