from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
from mteb._create_dataloaders import _custom_collate_fn
from mteb.mocks.mock_tasks import MockRetrievalTask

pytest.importorskip("tiktoken")
PILImage = pytest.importorskip("PIL.Image")
pytest.importorskip("torchvision")

import mteb.models.model_implementations.seed_1_6_embedding_models as seed_module  # noqa: E402

EMBED_DIM = 16


def _fake_post(*args: Any, **kwargs: Any) -> MagicMock:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"data": {"embedding": [3.0] * EMBED_DIM}}
    return response


def _make_model(monkeypatch):
    monkeypatch.setenv("VOLCES_AUTH_TOKEN", "test")
    meta = mteb.get_model_meta("Bytedance/Seed1.6-embedding")
    return seed_module.Seed16EmbeddingWrapper(
        model_name=meta.name, revision="1", **meta.loader_kwargs
    )


def _loader(with_text: bool) -> DataLoader:
    data = {"image": [PILImage.new("RGB", (8, 8)) for _ in range(3)]}
    if with_text:
        data["text"] = ["a", "b", "c"]
    ds = Dataset.from_dict(data).with_format("python")
    return DataLoader(ds, batch_size=2, collate_fn=_custom_collate_fn)


@pytest.mark.parametrize("with_text", [False, True])
def test_seed16_image_and_fused_embeddings(monkeypatch, with_text):
    model = _make_model(monkeypatch)
    with patch.object(seed_module.requests, "post", _fake_post):
        out = model.encode(
            _loader(with_text),
            task_metadata=MockRetrievalTask().metadata,
            hf_split="test",
            hf_subset="default",
        )
    assert out.shape == (3, EMBED_DIM)
    assert torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)
