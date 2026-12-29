from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class NomicBertDynamicNTKRotaryEmbedding(nn.Module):
    """Minimal replica of NomicBertDynamicNTKRotaryEmbedding's caching behavior."""

    def __init__(
        self,
        dim: int = 8,
        base: float = 10000.0,
        max_position_embeddings: int = 16,
        rotary_scaling_factor: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = float(base)
        self.max_position_embeddings = max_position_embeddings
        self.rotary_scaling_factor = rotary_scaling_factor
        self.inv_freq: torch.Tensor
        self.register_buffer("inv_freq", self._compute_inv_freq(), persistent=False)
        self._seq_len_cached = 0
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None

    def _compute_inv_freq(
        self, base: float | None = None, device: torch.device | None = None
    ) -> torch.Tensor:
        if base is None:
            base = self.base
        return 1.0 / (
            base
            ** (
                torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
                / self.dim
            )
        )

    def _update_cos_sin_cache(
        self, seqlen: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        if seqlen > self.max_position_embeddings:
            base = self.base * (
                (self.rotary_scaling_factor * seqlen / self.max_position_embeddings)
                - (self.rotary_scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            self.register_buffer(
                "inv_freq",
                self._compute_inv_freq(base=base, device=device),
                persistent=False,
            )

        if seqlen > self._seq_len_cached or self._cos_cached is None:
            self._seq_len_cached = seqlen
            t = torch.arange(seqlen, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq)
            self._cos_cached = torch.cos(freqs).to(dtype)
            self._sin_cached = torch.sin(freqs).to(dtype)

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        seqlen = qkv.shape[1]
        if seqlen > self._seq_len_cached:
            self._update_cos_sin_cache(seqlen, device=qkv.device, dtype=qkv.dtype)
        assert self._cos_cached is not None
        return self._cos_cached[:seqlen]


class _FakeSentenceTransformer(nn.Module):
    prompts: dict[str, str] = {}
    default_prompt_name: str | None = None
    similarity = MagicMock()

    def __init__(self) -> None:
        super().__init__()
        self.rotary = NomicBertDynamicNTKRotaryEmbedding()


def test_nomic_rotary_tables_reset_after_long_sequence() -> None:
    st_model = _FakeSentenceTransformer()
    with patch.object(
        ModelMeta,
        "from_sentence_transformer_model",
        return_value=ModelMeta.create_empty(),
    ):
        SentenceTransformerEncoderWrapper(cast("SentenceTransformer", st_model))

    short = torch.zeros(1, 8, 3, 1, 8)
    long = torch.zeros(1, 32, 3, 1, 8)
    medium_long = torch.zeros(1, 24, 3, 1, 8)

    before = st_model.rotary(short).clone()
    st_model.rotary(long)
    after = st_model.rotary(short).clone()
    assert torch.allclose(before, after)

    fresh_rotary = NomicBertDynamicNTKRotaryEmbedding()
    expected_medium = fresh_rotary(medium_long).clone()
    actual_medium = st_model.rotary(medium_long).clone()
    assert torch.allclose(expected_medium, actual_medium)
