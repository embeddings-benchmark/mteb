from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
import mteb.models.model_implementations.semantic_router_multimodal_models as sr

MODEL_NAME = "llm-semantic-router/multi-modal-embed-small"


class _FakeSmallModel(torch.nn.Module):
    def load_checkpoint(self, path: str) -> None:
        pass

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        return F.normalize(torch.randn(len(texts), 384), dim=-1)


def _encode(**load_kwargs: int) -> torch.Tensor:
    with (
        mock.patch("huggingface_hub.hf_hub_download", return_value="model.pt"),
        mock.patch.object(
            sr, "_multimodal_embed_small_class", return_value=_FakeSmallModel
        ),
        mock.patch("mteb.models.model_meta.ModelMeta._check_requirements"),
    ):
        model = mteb.get_model(MODEL_NAME, device="cpu", **load_kwargs)
        dataloader = DataLoader(
            Dataset.from_dict({"text": ["a", "b", "c"]}), batch_size=2
        )
        task = mteb.get_task("STS12")
        return model.encode(
            dataloader,
            task_metadata=task.metadata,
            hf_split="test",
            hf_subset="default",
        )


@pytest.mark.parametrize("embed_dim", [32, 64, 256])
def test_embed_dim_truncates(embed_dim: int):
    out = _encode(embed_dim=embed_dim)
    assert tuple(out.shape) == (3, embed_dim)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_default_is_full_dim():
    out = _encode()
    assert tuple(out.shape) == (3, 384)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-5)
