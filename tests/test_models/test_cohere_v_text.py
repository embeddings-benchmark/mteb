from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("cohere")

import mteb
from mteb._create_dataloaders import _create_dataloader_from_texts
from mteb.types import PromptType


class _FakeClient:
    def __init__(self):
        self.input_types = []

    def tokenize(self, text, model):
        return types.SimpleNamespace(tokens=[1, 2])

    def embed(self, **kwargs: Any):
        self.input_types.append(kwargs["input_type"])
        return types.SimpleNamespace(
            embeddings=types.SimpleNamespace(
                float=[[0.1, 0.2, 0.3, 0.4] for _ in kwargs["texts"]]
            )
        )


@pytest.fixture
def model(monkeypatch):
    try:
        import torchvision  # noqa: F401
    except ImportError:
        tv = types.ModuleType("torchvision")
        tv.transforms = MagicMock()
        monkeypatch.setitem(sys.modules, "torchvision", tv)
        monkeypatch.setitem(sys.modules, "torchvision.transforms", tv.transforms)
    monkeypatch.setenv("COHERE_API_KEY", "dummy")
    from mteb.models.model_implementations.cohere_v import cohere_v_loader

    m = cohere_v_loader(
        "cohere/embed-english-v3.0", model_api_name="embed-english-v3.0"
    )
    m.client = _FakeClient()
    return m


@pytest.mark.parametrize(
    ("prompt_type", "expected"),
    [
        (PromptType.query, "search_query"),
        (PromptType.document, "search_document"),
        (None, "search_document"),
    ],
)
def test_text_input_type_follows_prompt_type(model, prompt_type, expected):
    dl = _create_dataloader_from_texts(["what is a cat?"])
    model.encode(
        dl,
        task_metadata=mteb.get_task("NFCorpus").metadata,
        hf_split="test",
        hf_subset="default",
        prompt_type=prompt_type,
        show_progress_bar=False,
    )
    assert model.client.input_types == [expected]
