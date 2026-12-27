from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from datasets import Dataset

import mteb
from mteb import HybridSearch
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.hybrid_wrappers import fuse_dbsf, fuse_rrf


def test_hybrid_search_init_and_meta():
    """Test the initialization, weight validation, and metadata generation of hybrid search wrapper."""
    m1 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=32)
    m2 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=10)

    hybrid = HybridSearch([m1, m2], fusion_strategy="dbsf")
    assert len(hybrid.wrapped_models) == 2
    assert len(hybrid.weights) == 2
    assert hybrid.weights == [0.5, 0.5]

    hybrid_weighted = HybridSearch([m1, m2], weights=[0.7, 0.3], fusion_strategy="dbsf")
    assert hybrid_weighted.weights == [0.7, 0.3]

    meta = hybrid.mteb_model_meta
    assert (
        meta.name
        == "mteb/baseline-hybrid-dbsf-baseline-random-encoder-baseline-random-encoder"
    )
    assert meta.model_type == ["hybrid"]

    with pytest.raises(
        ValueError, match="Length of weights must match the number of models"
    ):
        HybridSearch([m1, m2], weights=[0.5], fusion_strategy="dbsf")

    with pytest.raises(
        TypeError,
        match="Expected a SearchProtocol, EncoderProtocol, or CrossEncoderProtocol",
    ):
        HybridSearch([m1, "not-a-model"], fusion_strategy="dbsf")

    with pytest.raises(
        ValueError, match="At least two models must be provided for hybrid search"
    ):
        HybridSearch([m1], fusion_strategy="dbsf")

    with pytest.raises(ValueError, match="sub_model_top_k must be greater than 0"):
        HybridSearch([m1, m2], sub_model_top_k=0, fusion_strategy="dbsf")


def test_dbsf_fusion_logic():
    """Verify that Distribution-Based Score Fusion (DBSF) normalizes and fuses scores correctly."""
    m1 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=32)
    m2 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=10)
    hybrid = HybridSearch([m1, m2], weights=[0.6, 0.4], fusion_strategy="dbsf")

    scores1 = {"doc1": 1.0, "doc2": 2.0, "doc3": 3.0}
    scores2 = {"doc1": 10.0, "doc2": 10.0}

    fused = hybrid.fuse([scores1, scores2])

    mu = np.mean([1.0, 2.0, 3.0])
    sigma = np.std([1.0, 2.0, 3.0])
    denom = 6 * sigma

    norm1_doc1 = (1.0 - (mu - 3 * sigma)) / denom
    expected_doc1 = 0.6 * norm1_doc1 + 0.2

    norm1_doc3 = (3.0 - (mu - 3 * sigma)) / denom
    expected_doc3 = 0.6 * norm1_doc3

    assert pytest.approx(fused["doc1"]) == expected_doc1
    assert pytest.approx(fused["doc2"]) == 0.5
    assert pytest.approx(fused["doc3"]) == expected_doc3


def test_dbsf_keeps_order_of_scores_beyond_three_sigma():
    """A few strong matches among many weak ones lie more than 3 sigma above the mean."""
    weak = {f"weak{i}": 0.0 for i in range(98)}
    scores = {"best": 10.0, "second": 8.0, **weak}
    values = np.array(list(scores.values()))
    assert (8.0 - values.mean()) / values.std() > 3

    fused = fuse_dbsf([scores, {"second": 1.0, "best": 1.0}], [0.5, 0.5])

    assert fused["best"] > fused["second"] > fused["weak0"]


def test_rrf_fusion_logic():
    """Verify that Reciprocal Rank Fusion (RRF) computes rank reciprocal scores correctly."""
    m1 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=32)
    m2 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=10)
    hybrid = HybridSearch([m1, m2], weights=[0.5, 0.5], fusion_strategy="rrf", rrf_k=60)

    scores1 = {"doc1": 10.0, "doc2": 5.0}
    scores2 = {"doc2": 8.0, "doc1": 2.0}

    fused = hybrid.fuse([scores1, scores2])
    expected_doc1 = 0.5 * (1 / 61) + 0.5 * (1 / 62)
    expected_doc2 = 0.5 * (1 / 62) + 0.5 * (1 / 61)

    assert pytest.approx(fused["doc1"]) == expected_doc1
    assert pytest.approx(fused["doc2"]) == expected_doc2


def test_rrf_ties_are_independent_of_insertion_order():
    scores = {"doc_a": 1.0, "doc_z": 1.0}
    expected = {"doc_z": 1 / 61, "doc_a": 1 / 62}

    assert fuse_rrf([scores], [1.0]) == pytest.approx(expected)
    assert fuse_rrf([dict(reversed(scores.items()))], [1.0]) == pytest.approx(expected)


def test_relative_score_fusion_logic():
    """Verify that Relative Score Fusion normalizes and fuses scores using min-max scaling."""
    m1 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=32)
    m2 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=10)
    hybrid = HybridSearch([m1, m2], weights=[0.7, 0.3], fusion_strategy="rsf")

    scores1 = {
        "doc1": 1.0,
        "doc2": 2.0,
        "doc3": 5.0,
    }
    scores2 = {"doc1": 10.0, "doc2": 10.0}

    fused = hybrid.fuse([scores1, scores2])

    assert pytest.approx(fused["doc1"]) == 0.15
    assert pytest.approx(fused["doc2"]) == 0.325
    assert pytest.approx(fused["doc3"]) == 0.7


def test_hybrid_search_e2e_retrieval():
    """Verify that all hybrid search wrappers can successfully evaluate a retrieval task."""
    m1 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=32)
    m2 = mteb.get_model("mteb/baseline-random-encoder", embed_dim=10)

    for strategy in [
        "dbsf",
        "rrf",
        "rsf",
    ]:
        hybrid = HybridSearch([m1, m2], fusion_strategy=strategy)
        task = MockRetrievalTask()
        results = mteb.evaluate(hybrid, task, cache=None)
        assert len(results) == 1
        assert results[0].get_score() == pytest.approx(0.63093)


def test_hybrid_search_with_cross_encoder():
    """Verify that hybrid search can fuse a CrossEncoder and a retriever model when top_ranked is provided."""
    retriever = mteb.get_model("mteb/baseline-random-encoder", embed_dim=32)
    cross_encoder = mteb.get_model("mteb/baseline-random-cross-encoder")

    # Patch predict to act as a mock returning constant scores
    cross_encoder.predict = lambda inputs1, inputs2, **kwargs: np.ones(
        len(inputs2.dataset)
    )

    hybrid = HybridSearch([retriever, cross_encoder], fusion_strategy="dbsf")
    task = MockRetrievalTask()

    corpus = Dataset.from_list(
        [
            {"id": "doc1", "text": "document one"},
            {"id": "doc2", "text": "document two"},
        ]
    )
    hybrid.index(
        corpus=corpus,
        task_metadata=task.metadata,
        hf_split="test",
        hf_subset="default",
        encode_kwargs={},
    )

    res = hybrid.search(
        queries=Dataset.from_list([{"id": "q1", "text": "query"}]),
        task_metadata=task.metadata,
        hf_split="test",
        hf_subset="default",
        top_k=2,
        encode_kwargs={},
        top_ranked={"q1": ["doc1", "doc2"]},
    )
    assert list(res.keys()) == ["q1"]
    assert len(res["q1"]) == 2


def test_hybrid_search_settings_are_recorded_as_experiment():
    """Non-default settings must not share cached results with the default model."""

    def experiment_name(*sub_model_kwargs: dict[str, Any], **kwargs: Any) -> str | None:
        models = [
            mteb.get_model("mteb/baseline-random-encoder", **model_kwargs)
            for model_kwargs in sub_model_kwargs or ({}, {})
        ]
        return HybridSearch(models, **kwargs).mteb_model_meta.experiment_name

    assert experiment_name() is None
    assert experiment_name(weights=[0.5, 0.5], rrf_k=60) is None

    names = [
        experiment_name(weights=[0.9, 0.1]),
        experiment_name(weights=[0.1, 0.9]),
        experiment_name(rrf_k=10),
        experiment_name(sub_model_top_k=500),
        experiment_name({"embed_dim": 10}, {}),
        experiment_name({}, {"embed_dim": 10}),
    ]
    assert None not in names
    assert len(set(names)) == len(names)
    # rrf_k has no effect on the other fusion strategies
    assert experiment_name(fusion_strategy="dbsf", rrf_k=10) is None


def test_registered_hybrid_model_retrieval():
    """Verify that a registered hybrid model can be loaded and its metadata is correct."""
    pytest.importorskip("bm25s", reason="bm25s not installed")
    pytest.importorskip("Stemmer", reason="PyStemmer not installed")

    meta = mteb.get_model_meta(
        "mteb/baseline-hybrid-rrf-baseline-bm25s-multilingual-e5-small"
    )
    assert meta is not None
    assert meta.name == "mteb/baseline-hybrid-rrf-baseline-bm25s-multilingual-e5-small"
    assert meta.model_type == ["hybrid"]

    model = mteb.get_model(
        "mteb/baseline-hybrid-rrf-baseline-bm25s-multilingual-e5-small"
    )
    assert isinstance(model, HybridSearch)
    assert len(model.wrapped_models) == 2


def test_hybrid_search_does_not_decode_query_media_for_ids(monkeypatch):
    """Fusing sub-model results must read query IDs without decoding media columns."""
    from datasets import Image as ImageFeature
    from PIL import Image

    red, blue = Image.new("RGB", (4, 4), "red"), Image.new("RGB", (4, 4), "blue")
    task_metadata = MockRetrievalTask().metadata.model_copy(
        update={"category": "i2t", "modalities": ["image", "text"]}
    )
    queries = Dataset.from_dict({"id": ["q0", "q1"], "image": [red, blue]})

    decode_calls = 0
    original_decode = ImageFeature.decode_example

    def counting_decode(self, value, token_per_repo_id=None):
        nonlocal decode_calls
        decode_calls += 1
        return original_decode(self, value, token_per_repo_id=token_per_repo_id)

    monkeypatch.setattr(ImageFeature, "decode_example", counting_decode)

    class StubSearchModel:
        mteb_model_meta = mteb.get_model("mteb/baseline-random-encoder").mteb_model_meta

        def index(self, *args: Any, **kwargs: Any):
            pass

        def search(self, *args: Any, **kwargs: Any):
            return {"q0": {"d0": 1.0}, "q1": {"d1": 1.0}}

    hybrid = HybridSearch([StubSearchModel(), StubSearchModel()], fusion_strategy="rrf")
    results = hybrid.search(
        queries=queries,
        task_metadata=task_metadata,
        hf_split="test",
        hf_subset="default",
        top_k=1,
        encode_kwargs={},
    )

    assert list(results) == ["q0", "q1"]
    assert decode_calls == 0
