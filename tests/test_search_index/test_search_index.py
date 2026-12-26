import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

import mteb
from mteb.abstasks import AbsTaskRetrieval
from mteb.mocks.mock_tasks import (
    MockRerankingTask,
    MockRetrievalTask,
)
from mteb.models import SearchEncoderWrapper
from mteb.models.model_meta import ScoringFunction
from mteb.models.search_encoder_index import FaissSearchIndex, MuveraSearchIndex
from mteb.similarity_functions import max_sim


@pytest.mark.parametrize(
    "task",
    [
        MockRetrievalTask(),
        MockRerankingTask(),
    ],
)
@pytest.mark.parametrize(
    "similarity",
    [ScoringFunction.DOT_PRODUCT, ScoringFunction.COSINE, ScoringFunction.EUCLIDEAN],
)
def test_retrieval_backends(
    task: AbsTaskRetrieval, similarity: ScoringFunction, tmp_path: Path
):
    """Test different retrieval backends for retrieval and reranking tasks."""
    pytest.importorskip("faiss", reason="faiss is not installed")
    model = mteb.get_model("mteb/baseline-random-encoder")
    model_meta = deepcopy(model.mteb_model_meta)
    model_meta = model_meta.model_copy(update={"similarity_fn_name": similarity})
    model.mteb_model_meta = model_meta

    faiss_backend = SearchEncoderWrapper(model, index_backend=FaissSearchIndex(model))

    python_backend_predictions = tmp_path / "python_backend_predictions"
    faiss_backend_predictions = tmp_path / "faiss_backend_predictions"

    python_results = mteb.evaluate(
        model,
        task,
        prediction_folder=python_backend_predictions,
        cache=None,
    )
    faiss_results = mteb.evaluate(
        faiss_backend,
        task,
        prediction_folder=faiss_backend_predictions,
        cache=None,
    )

    assert (
        python_results.task_results[0].get_score()
        == faiss_results.task_results[0].get_score()
    )

    with task._predictions_path(python_backend_predictions).open(encoding="utf-8") as f:
        full_python_predictions = json.load(f)
        python_predictions = full_python_predictions["default"]["test"]

    with task._predictions_path(faiss_backend_predictions).open(encoding="utf-8") as f:
        full_faiss_predictions = json.load(f)
        faiss_predictions = full_faiss_predictions["default"]["test"]

    for python_pred_key, faiss_pred_key in zip(
        sorted(python_predictions.keys()), sorted(faiss_predictions.keys()), strict=True
    ):
        assert python_pred_key == faiss_pred_key
        assert python_predictions[python_pred_key] == pytest.approx(
            faiss_predictions[faiss_pred_key]
        )


@pytest.mark.parametrize(
    "dtype_name",
    [
        name
        for name in ("bfloat16", "float8_e4m3fn", "float8_e5m2")
        if hasattr(torch, name)
    ],
)
def test_faiss_low_precision_embeddings(dtype_name: str) -> None:
    pytest.importorskip("faiss")
    model = mteb.get_model("mteb/baseline-random-encoder")
    assert isinstance(model, mteb.EncoderProtocol)
    backend = FaissSearchIndex(model)
    vectors = torch.eye(2).to(getattr(torch, dtype_name))
    backend.add_documents(vectors, ["a", "b"])
    scores, indices = backend.search(vectors, top_k=1, similarity_fn=model.similarity)
    assert indices == [[0], [1]]
    assert scores == [[1.0], [1.0]]


@pytest.mark.parametrize("second_candidates", [["d2"], []], ids=["unequal", "empty"])
def test_faiss_euclidean_reranking_candidate_lengths(
    second_candidates: list[str],
) -> None:
    """Euclidean scores support unequal candidate counts, including empty rows."""
    pytest.importorskip("faiss", reason="faiss is not installed")
    model = mteb.get_model("mteb/baseline-random-encoder")
    model.mteb_model_meta = model.mteb_model_meta.model_copy(
        update={"similarity_fn_name": ScoringFunction.EUCLIDEAN}
    )
    backend = FaissSearchIndex(model)
    backend.add_documents(
        np.array([[1, 0], [3, 1], [4, 4]], dtype=np.float32),
        ["d1", "d2", "d3"],
    )

    scores, indices = backend.search(
        np.array([[1, 0], [2, 1]], dtype=np.float32),
        top_k=5,
        similarity_fn=model.similarity,
        top_ranked={"q1": ["d3", "d1", "d2"], "q2": second_candidates},
        query_idx_to_id={0: "q1", 1: "q2"},
    )

    # Indices refer to positions within each query's candidate list.
    assert indices == [[1, 2, 0], [0] if second_candidates else []]
    assert scores[0] == pytest.approx([0, -np.sqrt(5), -5])
    assert scores[1] == pytest.approx([-1] if second_candidates else [])


@pytest.mark.parametrize("candidates", ["missing", "empty"])
@pytest.mark.parametrize("backend", ["colbert", "faiss"])
def test_reranking_missing_query_in_top_ranked(
    tmp_path: Path, candidates: str, backend: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Exclude queries without candidates for this evaluation only."""
    if backend == "faiss":
        pytest.importorskip("faiss", reason="faiss is not installed")
        encoder = mteb.get_model("mteb/baseline-random-encoder")
        model = SearchEncoderWrapper(encoder, index_backend=FaissSearchIndex(encoder))
    else:
        model = mteb.get_model("mteb/baseline-random-colbert")
    task = MockRerankingTask()
    task.load_data()
    top_ranked = task.dataset["default"]["test"]["top_ranked"]
    if candidates == "missing":
        del top_ranked["q2"]
    else:
        top_ranked["q2"] = []
    mteb.evaluate(model, task, prediction_folder=tmp_path, cache=None)

    with task._predictions_path(tmp_path).open(encoding="utf-8") as f:
        predictions = json.load(f)["default"]["test"]

    assert set(predictions) == {"q1"}
    assert set(predictions["q1"]) == {"d1", "d2"}
    assert "missing reranking candidates: 1" in caplog.text
    assert set(task.dataset["default"]["test"]["queries"]["id"]) == {"q1", "q2"}
    assert set(task.dataset["default"]["test"]["relevant_docs"]) == {"q1", "q2"}


def test_reranking_without_any_candidates() -> None:
    """Fail before encoding when no query can be scored."""
    task = MockRerankingTask()
    task.load_data()
    task.dataset["default"]["test"]["top_ranked"] = {"q1": []}
    model = mteb.get_model("mteb/baseline-random-colbert")

    with pytest.raises(ValueError, match="No queries remain for MockRerankingTask"):
        task.evaluate(model, encode_kwargs={})


class _SinglePartition:
    """One MUVERA partition with identity projection for a predictable shortlist."""

    @staticmethod
    def process_document(vectors: np.ndarray) -> np.ndarray:
        return vectors.mean(axis=0)

    @staticmethod
    def process_query(vectors: np.ndarray) -> np.ndarray:
        return vectors.sum(axis=0)


def test_muvera_shortlist_and_rerank() -> None:
    index = MuveraSearchIndex(_SinglePartition(), num_candidates=2)
    q = torch.tensor([[1.0, 0.0]])
    index.add_documents([q * 0.7, torch.cat([q, q * 0.2])], ["a", "b"])
    index.add_documents([torch.cat([q * 2, -q * 2]), -q], ["c", "d"])
    with pytest.raises(ValueError, match="unique"):
        index.add_documents([-q], ["a"])

    # The centroid ranks a above b and excludes c. MaxSim reverses the first two.
    assert index.search([q], 1, max_sim) == ([[1.0]], [[1]])
    assert index.search(
        [q, q, q],
        top_k=1,
        similarity_fn=max_sim,
        top_ranked={"q1": ["d", "c", "a"], "q2": []},
        query_idx_to_id={0: "q1", 1: "q2", 2: "missing"},
    ) == ([[2.0], [], []], [[1], [], []])

    values, indices = index.search([q], 10, max_sim)
    assert indices == [[2, 1, 0, 3]]
    assert values[0] == pytest.approx([2, 1, 0.7, -1])
    index.clear()
    with pytest.raises(ValueError, match="add_documents"):
        index.search([q], 1, max_sim)
    index.add_documents([q, q, q], ["a", "c", "b"])
    assert index.search(q[None].numpy(), 1, max_sim) == ([[1.0]], [[1]])


def test_muvera_matches_exhaustive_max_sim() -> None:
    muvera = pytest.importorskip("fastembed.postprocess.muvera")
    generator = torch.Generator().manual_seed(42)
    docs = [torch.randn((n, 16), generator=generator) for n in range(1, 12)]
    queries = [docs[1], docs[4]]
    index = MuveraSearchIndex(
        muvera.Muvera(dim=16, k_sim=4, r_reps=8, random_seed=42),
        num_candidates=len(docs),
    )
    index.add_documents(docs, [str(i) for i in range(len(docs))])
    scores, indices = index.search(queries, 5, max_sim)
    values, positions = max_sim(queries, docs).topk(5)
    assert indices == positions.tolist()
    torch.testing.assert_close(torch.tensor(scores), values)

    index.num_candidates = 6
    scores, indices = index.search(queries, 3, max_sim)
    for query, row, selected in zip(queries, scores, indices, strict=True):
        assert len(row) == len(selected) == 3
        expected = max_sim([query], [docs[i] for i in selected])
        torch.testing.assert_close(torch.tensor(row), expected[0])
