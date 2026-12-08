from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("cohere")
pytest.importorskip("PIL")

from datasets import Dataset, Features
from datasets import Image as HFImage
from PIL import Image
from torch.utils.data import DataLoader

from mteb._create_dataloaders import _custom_collate_fn
from mteb.models.model_implementations import cohere_v


class _Embeddings:
    float = [[0.1, 0.2, 0.3]]


class _Response:
    embeddings = _Embeddings()


def test_cohere_v_image_embeddings(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "dummy")
    monkeypatch.setattr(cohere_v.time, "sleep", lambda _: None)

    model = cohere_v.cohere_v_loader(
        "cohere/embed-english-v3.0", model_api_name="embed-english-v3.0"
    )
    calls = []

    def fake_embed(**kwargs: Any):
        calls.append(kwargs)
        return _Response()

    monkeypatch.setattr(model.client, "embed", fake_embed)

    images = [Image.new("RGB", (8, 8), c) for c in ("red", "blue")]
    ds = Dataset.from_dict({"image": images}, features=Features({"image": HFImage()}))
    loader = DataLoader(ds, batch_size=2, collate_fn=_custom_collate_fn)

    out = model.get_image_embeddings(loader, show_progress_bar=False)

    assert tuple(out.shape) == (2, 3)
    assert len(calls) == 2
    for call in calls:
        assert call["input_type"] == "image"
        assert len(call["images"]) == 1
        assert call["images"][0].startswith("data:image/jpeg;base64,")
