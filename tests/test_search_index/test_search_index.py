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
from mteb.models.search_encoder_index import FaissSearchIndex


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


@pytest.mark.parametrize(
    ("shape", "ids", "error"),
    [
        ((2,), ["flat"], "one embedding row"),
        ((1, 2), ["extra", "id"], "one embedding row"),
        ((2, 2), ["missing"], "one embedding row"),
        ((1, 3), ["wrong-dimension"], "dimension 2"),
    ],
)
def test_faiss_rejected_batch_preserves_document_ids(
    shape: tuple[int, ...], ids: list[str], error: str
) -> None:
    pytest.importorskip("faiss")
    model = mteb.get_model("mteb/baseline-random-encoder")
    model.mteb_model_meta = model.mteb_model_meta.model_copy(
        update={"similarity_fn_name": ScoringFunction.DOT_PRODUCT}
    )
    backend = FaissSearchIndex(model)
    backend.add_documents(np.array([[1, 0]], dtype=np.float32), ["first"])
    with pytest.raises(ValueError, match=error):
        backend.add_documents(np.ones(shape, dtype=np.float32), ids)

    query = np.array([[0, 1]], dtype=np.float32)
    backend.add_documents(query, ["second"])
    scores, indices = backend.search(query, 1, model.similarity)
    assert backend.idxs[indices[0][0]] == "second"
    assert scores == [[1.0]]

    scores, indices = backend.search(
        query,
        top_k=2,
        similarity_fn=model.similarity,
        top_ranked={"q": ["second", "first"]},
        query_idx_to_id={0: "q"},
    )
    assert indices == [[0, 1]]
    assert scores == [[1.0, 0.0]]


def test_faiss_rejects_nan_before_indexing() -> None:
    pytest.importorskip("faiss")
    model = mteb.get_model("mteb/baseline-random-encoder")
    assert isinstance(model, mteb.EncoderProtocol)
    with pytest.raises(ValueError, match="NaN"):
        FaissSearchIndex(model).add_documents(np.array([[np.nan]]), ["a"])
