from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image

from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.colpali_models import (
    ColPaliEngineWrapper as W,
)


def _make_stub_wrapper(
    *,
    process_texts: Callable[..., dict[str, Any]] | None = None,
    process_images: Callable[..., dict[str, Any]] | None = None,
    encode_input: Callable[..., torch.Tensor] | None = None,
    score: Callable[..., torch.Tensor] | None = None,
) -> SimpleNamespace:
    def _unexpected_score(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError(
            "processor.score should not be called for multi-vector inputs"
        )

    proc = SimpleNamespace(
        query_prefix="",
        query_augmentation_token="",
        process_texts=process_texts or (lambda x: {"i": torch.tensor(int(x[0]))}),
        process_images=process_images,
        score=score or _unexpected_score,
    )
    return SimpleNamespace(
        processor=proc,
        device="cpu",
        encode_input=encode_input,
    )


def test_colpali_wrapper_variable_length_docs_preserve_maxsim_ranking():
    """Variable-length multi-vector documents stay unpadded so padding cannot flip ranking (#6460)."""
    q = torch.tensor([[[1.0, 0.0]]])
    docs = [torch.tensor([[-1.0, 0.0]]), torch.tensor([[-0.6, 0.8], [-0.6, 0.8]])]
    w = _make_stub_wrapper(encode_input=lambda x: docs[x["i"]][None])

    encoded = W.get_text_embeddings(w, [{"text": ["0"]}, {"text": ["1"]}])

    assert isinstance(encoded, list)
    assert [t.shape for t in encoded] == [(1, 2), (2, 2)]

    batched_scores = W.similarity(w, q, encoded)
    pairwise_scores = torch.cat([W.similarity(w, q, d[None]) for d in docs], dim=1)

    torch.testing.assert_close(batched_scores, torch.tensor([[-1.0, -0.6]]))
    torch.testing.assert_close(batched_scores, pairwise_scores)


def test_colpali_wrapper_strips_intrabatch_attention_mask_padding():
    """Intra-batch padding marked by attention_mask=0 is removed for multi-vector outputs."""
    q = torch.tensor([[[1.0, 0.0]]])
    outs = torch.tensor(
        [
            [[-1.0, 0.0], [0.0, 0.0]],
            [[-0.6, 0.8], [-0.6, 0.8]],
        ]
    )
    mask = torch.tensor([[1, 0], [1, 1]])
    w = _make_stub_wrapper(
        process_texts=lambda x: {"attention_mask": mask},
        encode_input=lambda x: outs,
    )

    encoded = W.get_text_embeddings(w, [{"text": ["short", "long"]}])

    assert isinstance(encoded, list)
    assert [t.shape for t in encoded] == [(1, 2), (2, 2)]
    torch.testing.assert_close(
        W.similarity(w, q, encoded), torch.tensor([[-1.0, -0.6]])
    )


def test_colpali_wrapper_fused_text_and_image_embeddings(
    monkeypatch: pytest.MonkeyPatch,
):
    """Fusing text and image multi-vector outputs concatenates per sample without zero padding."""
    if "torchvision" not in sys.modules:
        tv = ModuleType("torchvision")
        transforms = ModuleType("torchvision.transforms")
        functional = ModuleType("torchvision.transforms.functional")
        tv.transforms = transforms  # type: ignore[attr-defined]
        transforms.functional = functional  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torchvision", tv)
        monkeypatch.setitem(sys.modules, "torchvision.transforms", transforms)
        monkeypatch.setitem(
            sys.modules, "torchvision.transforms.functional", functional
        )

    text_outs = [torch.tensor([[-1.0, 0.0]]), torch.tensor([[-0.5, 0.0], [-0.5, 0.0]])]
    img_outs = [torch.tensor([[-0.8, 0.0], [-0.8, 0.0]]), torch.tensor([[-0.2, 0.0]])]

    def encode_input(inputs: dict[str, Any]) -> torch.Tensor:
        if "text_idx" in inputs:
            return text_outs[int(inputs["text_idx"])][None]
        return img_outs[int(inputs["img_idx"])][None]

    w = _make_stub_wrapper(
        process_texts=lambda x: {"text_idx": torch.tensor(int(x[0]))},
        process_images=lambda imgs: {"img_idx": torch.tensor(imgs[0].info["idx"])},
        encode_input=encode_input,
    )
    w.get_text_embeddings = lambda inputs, **kw: W.get_text_embeddings(w, inputs, **kw)
    w.get_image_embeddings = lambda inputs, **kw: W.get_image_embeddings(
        w, inputs, **kw
    )

    img0 = Image.new("RGB", (2, 2))
    img0.info["idx"] = 0
    img1 = Image.new("RGB", (2, 2))
    img1.info["idx"] = 1

    class FakeLoader:
        def __init__(self, batches: list[dict[str, Any]]) -> None:
            self._batches = batches
            self.dataset = SimpleNamespace(features={"text": None, "image": None})

        def __iter__(self) -> Iterator[dict[str, Any]]:
            return iter(self._batches)

    loader = FakeLoader(
        [
            {"text": ["0"], "image": [img0]},
            {"text": ["1"], "image": [img1]},
        ]
    )

    fused = W.encode(
        w,
        loader,
        task_metadata=MockRetrievalTask.metadata,
        hf_split="test",
        hf_subset="default",
    )

    assert isinstance(fused, list)
    assert [t.shape for t in fused] == [(3, 2), (3, 2)]
    q = torch.tensor([[[1.0, 0.0]]])
    torch.testing.assert_close(W.similarity(w, q, fused), torch.tensor([[-0.8, -0.2]]))


def test_colpali_wrapper_caller_supplied_3d_tensor_preserves_zero_rows():
    """Caller-supplied 3D tensors are scored verbatim, keeping legitimate zero vectors."""
    q = torch.tensor([[[1.0, 0.0]]])
    docs = torch.tensor(
        [
            [[-1.0, 0.0], [0.0, 0.0]],
            [[-0.6, 0.8], [-0.6, 0.8]],
        ]
    )
    w = _make_stub_wrapper()

    torch.testing.assert_close(W.similarity(w, q, docs), torch.tensor([[0.0, -0.6]]))


def test_colpali_wrapper_single_vector_subclass_behavior_preserved():
    """Dense 2D subclasses keep returning a 2D tensor and delegating similarity to processor.score."""
    calls: list[tuple[torch.Tensor, torch.Tensor, str]] = []

    def score(a: torch.Tensor, b: torch.Tensor, device: str) -> torch.Tensor:
        calls.append((a, b, device))
        return a @ b.T

    vecs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    w = _make_stub_wrapper(
        process_texts=lambda x: {"ids": torch.tensor([0, 1])},
        encode_input=lambda x: vecs,
        score=score,
    )

    encoded = W.get_text_embeddings(w, [{"text": ["a", "b"]}])

    assert isinstance(encoded, torch.Tensor)
    assert encoded.shape == (2, 2)
    sim = W.similarity(w, encoded, encoded)
    assert len(calls) == 1
    assert calls[0][2] == "cpu"
    torch.testing.assert_close(sim, vecs @ vecs.T)
