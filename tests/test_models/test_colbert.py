import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models import CachedMultiVectorWrapper
from mteb.models.model_implementations.pylate_models import MultiVectorModel, colbert_v2
from mteb.types import PromptType


@pytest.fixture
def colbert(monkeypatch: pytest.MonkeyPatch) -> Mock:
    model = Mock(prompts=None)
    model.encode.return_value = [torch.ones((2, 3))]

    pylate = ModuleType("pylate")
    pylate.models = ModuleType("pylate.models")
    pylate.models.ColBERT = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "pylate", pylate)
    monkeypatch.setitem(sys.modules, "pylate.models", pylate.models)
    return model


@pytest.mark.parametrize(
    ("built_in_prompts", "model_prompts", "expected_prompts"),
    [
        pytest.param({}, None, None, id="empty-built-in"),
        pytest.param(None, None, None, id="no-built-in"),
        pytest.param({}, {}, None, id="both-empty"),
        pytest.param(None, {}, None, id="empty-explicit-only"),
        pytest.param({"query": "q: "}, None, {"query": "q: "}, id="built-in"),
        pytest.param({"query": "q: "}, {}, {"query": "q: "}, id="empty-override"),
        pytest.param(None, {"query": "custom: "}, {"query": "custom: "}, id="explicit"),
        pytest.param(
            {"query": "q: ", "document": "d: "},
            {"query": "custom: "},
            {"query": "custom: "},
            id="explicit-override",
        ),
    ],
)
def test_multi_vector_model_prompts(
    colbert, built_in_prompts, model_prompts, expected_prompts
):
    colbert.prompts = built_in_prompts
    model = MultiVectorModel("test-colbert", model_prompts=model_prompts)
    inputs = DataLoader(Dataset.from_dict({"text": ["example"]}))

    result = model._encode(
        inputs,
        task_metadata=MockRetrievalTask().metadata,
        hf_split="test",
        hf_subset="default",
        prompt_type=PromptType.query,
    )

    assert result is colbert.encode.return_value
    assert model.model_prompts == expected_prompts
    expected_prompt = expected_prompts["query"] if expected_prompts else None
    colbert.encode.assert_called_once_with(
        ["example"], prompt=expected_prompt, is_query=True
    )


def test_multi_vector_model_validates_explicit_prompts(colbert):
    colbert.prompts = {"query": "q: "}
    with (
        pytest.warns(UserWarning, match="Task name unknown-prompt is not valid"),
        pytest.raises(KeyError, match="unknown-prompt"),
    ):
        MultiVectorModel("test-colbert", model_prompts={"unknown-prompt": "custom: "})


def test_cached_multi_vector_model_without_prompts(colbert, monkeypatch, tmp_path):
    colbert.prompts = {}
    model = MultiVectorModel("test-colbert")
    monkeypatch.setattr(model, "mteb_model_meta", colbert_v2, raising=False)
    cached_model = CachedMultiVectorWrapper(model, tmp_path)
    inputs = DataLoader(Dataset.from_dict({"text": ["example"]}))
    encode_kwargs = {
        "task_metadata": MockRetrievalTask().metadata,
        "hf_split": "test",
        "hf_subset": "default",
        "prompt_type": PromptType.query,
    }

    try:
        fresh = cached_model._encode(inputs, **encode_kwargs)
        cached = cached_model._encode(inputs, **encode_kwargs)
    finally:
        cached_model.close()

    assert model.model_prompts is None
    torch.testing.assert_close(fresh, colbert.encode.return_value)
    torch.testing.assert_close(cached, fresh)
    colbert.encode.assert_called_once_with(["example"], prompt=None, is_query=True)


@pytest.mark.parametrize("model_name", ["colbert-ir/colbertv2.0"])
@pytest.mark.parametrize("task", [MockRetrievalTask()])
def test_colbert_model_e2e(task: AbsTask, model_name: str, tmp_path: Path):
    pytest.importorskip("pylate", reason="pylate not installed")
    task._eval_splits = ["test"]

    model = mteb.get_model(model_name)
    results = mteb.evaluate(model, task, cache=None)

    result = results[0]
    assert result.scores["test"][0]["ndcg_at_1"] == 0.0
