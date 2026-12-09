import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from datasets import Dataset

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.pylate_models import MultiVectorModel


@pytest.mark.parametrize("model_name", ["colbert-ir/colbertv2.0"])
@pytest.mark.parametrize("task", [MockRetrievalTask()])
def test_colbert_model_e2e(task: AbsTask, model_name: str, tmp_path: Path):
    pytest.importorskip("pylate", reason="pylate not installed")
    task._eval_splits = ["test"]

    model = mteb.get_model(model_name)
    results = mteb.evaluate(model, task, cache=None)

    result = results[0]
    assert result.scores["test"][0]["ndcg_at_1"] == 0.0


class _FakeColBERT:
    """Stands in for `pylate.models.ColBERT`, so the test needs neither PyLate nor a checkpoint."""

    prompts = {"query": "", "document": ""}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @staticmethod
    def encode(sentences: list[str], **kwargs: Any) -> list[np.ndarray]:
        # token counts vary with the text, so documents are zero-padded when scored
        return [
            np.random.default_rng(list(text.encode()))
            .standard_normal((2 + len(text) % 6, 8))
            .astype(np.float32)
            for text in sentences
        ]


def test_colbert_exact_search_scores_every_document(monkeypatch):
    pylate = types.ModuleType("pylate")
    pylate.models = types.ModuleType("pylate.models")
    pylate.models.ColBERT = _FakeColBERT
    monkeypatch.setitem(sys.modules, "pylate", pylate)
    monkeypatch.setitem(sys.modules, "pylate.models", pylate.models)
    corpus = Dataset.from_dict(
        {
            "id": [f"d{i}" for i in range(10)],
            "text": [" ".join([f"document {i}"] * (1 + i % 3)) for i in range(10)],
        }
    )
    queries = Dataset.from_dict({"id": ["q1", "q2"], "text": ["a query", "query two"]})
    kwargs = {
        "task_metadata": MockRetrievalTask().metadata,
        "hf_split": "test",
        "hf_subset": "default",
        "encode_kwargs": {},
        "num_proc": None,
    }

    model = MultiVectorModel("fake/colbert", use_plaid_index=False)
    model.corpus_chunk_size = 4  # three chunks of the corpus
    model.index(corpus, **kwargs)
    results = model.search(queries, top_k=3, **kwargs)

    documents = _FakeColBERT.encode(corpus["text"])
    for query_id, query in zip(
        queries["id"], _FakeColBERT.encode(queries["text"]), strict=True
    ):
        maxsim = {
            doc_id: float((query @ doc.T).max(axis=1).sum())
            for doc_id, doc in zip(corpus["id"], documents, strict=True)
        }
        top_3 = sorted(maxsim, key=maxsim.__getitem__, reverse=True)[:3]
        assert results[query_id] == pytest.approx({d: maxsim[d] for d in top_3})
