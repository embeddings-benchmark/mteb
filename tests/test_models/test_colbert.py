from pathlib import Path

import pytest

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.pylate_models import _resolve_model_prompts


@pytest.mark.parametrize(
    ("built_in", "explicit", "expected"),
    [
        (None, None, None),
        ({}, None, None),
        ({}, {}, None),
        (None, {}, None),
        ({"query": "q: "}, None, {"query": "q: "}),
        ({"query": "q: "}, {}, {"query": "q: "}),
        (None, {"query": "custom: "}, {"query": "custom: "}),
        (
            {"query": "q: ", "document": "d: "},
            {"query": "custom: "},
            {"query": "custom: "},
        ),
    ],
)
def test_multi_vector_model_prompts(built_in, explicit, expected):
    assert _resolve_model_prompts(built_in, explicit) == expected


def test_multi_vector_model_validates_explicit_prompts():
    with (
        pytest.warns(UserWarning, match="unknown-prompt"),
        pytest.raises(KeyError, match="unknown-prompt"),
    ):
        _resolve_model_prompts(None, {"unknown-prompt": "custom: "})


@pytest.mark.parametrize("model_name", ["colbert-ir/colbertv2.0"])
@pytest.mark.parametrize("task", [MockRetrievalTask()])
def test_colbert_model_e2e(task: AbsTask, model_name: str, tmp_path: Path):
    pytest.importorskip("pylate", reason="pylate not installed")
    task._eval_splits = ["test"]

    model = mteb.get_model(model_name)
    results = mteb.evaluate(model, task, cache=None)

    result = results[0]
    assert result.scores["test"][0]["ndcg_at_1"] == 0.0
