from __future__ import annotations

import pytest

from mteb.models.model_implementations.google_gemini import (
    _format_gemini_embedding_2_text,
)
from mteb.types import PromptType


@pytest.mark.parametrize(
    ("google_task_type", "expected"),
    [
        ("RETRIEVAL_QUERY", "task: search result | query: example text"),
        ("QUESTION_ANSWERING", "task: question answering | query: example text"),
        ("FACT_VERIFICATION", "task: fact checking | query: example text"),
        ("CLASSIFICATION", "task: classification | query: example text"),
        ("CLUSTERING", "task: clustering | query: example text"),
        ("SEMANTIC_SIMILARITY", "task: sentence similarity | query: example text"),
    ],
)
def test_gemini_embedding_2_formats_task_prefixes(
    google_task_type: str, expected: str
) -> None:
    assert (
        _format_gemini_embedding_2_text(
            "example text", google_task_type, PromptType.query
        )
        == expected
    )


def test_gemini_embedding_2_formats_documents_with_title() -> None:
    assert (
        _format_gemini_embedding_2_text(
            "example text", "FACT_VERIFICATION", PromptType.document, "Example"
        )
        == "title: Example | text: example text"
    )


def test_gemini_embedding_2_formats_documents_without_title() -> None:
    assert (
        _format_gemini_embedding_2_text(
            "example text", "FACT_VERIFICATION", PromptType.document
        )
        == "title: none | text: example text"
    )


def test_gemini_embedding_2_leaves_unknown_task_type_unchanged() -> None:
    assert _format_gemini_embedding_2_text("example text", None, None) == "example text"


def _stub_vertexai(monkeypatch: pytest.MonkeyPatch, native_dim: int) -> list[dict]:
    import sys
    import types

    calls: list[dict] = []

    class _Emb:
        def __init__(self, n: int) -> None:
            self.values = [0.0] * n

    class TextEmbeddingInput:
        def __init__(self, text, task_type=None, title=None) -> None:
            self.text = text

    class TextEmbeddingModel:
        @classmethod
        def from_pretrained(cls, name: str) -> TextEmbeddingModel:
            return cls()

        def get_embeddings(self, batch: list, **kwargs: int) -> list[_Emb]:
            calls.append(kwargs)
            n = kwargs.get("output_dimensionality", native_dim)
            return [_Emb(n) for _ in batch]

    vertexai = types.ModuleType("vertexai")
    language_models = types.ModuleType("vertexai.language_models")
    language_models.TextEmbeddingInput = TextEmbeddingInput
    language_models.TextEmbeddingModel = TextEmbeddingModel
    vertexai.language_models = language_models
    monkeypatch.setitem(sys.modules, "vertexai", vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.language_models", language_models)
    return calls


def _encode_two_texts(model_name: str):
    from torch.utils.data import DataLoader

    import mteb

    meta = mteb.get_model_meta(model_name)
    model = meta.loader(meta.name, revision=meta.revision, **meta.loader_kwargs)
    task = mteb.get_task("STS12")
    dl = DataLoader(
        [{"text": "hello"}, {"text": "world"}],
        batch_size=2,
        collate_fn=lambda b: {"text": [x["text"] for x in b]},
    )
    return model.encode(
        dl, task_metadata=task.metadata, hf_split="test", hf_subset="default"
    )


def test_gemini_embedding_001_requests_native_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_vertexai(monkeypatch, native_dim=3072)
    emb = _encode_two_texts("google/gemini-embedding-001")
    assert calls == [{"output_dimensionality": 3072}]
    assert emb.shape == (2, 3072)


def test_text_embedding_004_keeps_native_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_vertexai(monkeypatch, native_dim=768)
    emb = _encode_two_texts("google/text-embedding-004")
    assert calls == [{}]
    assert emb.shape == (2, 768)
