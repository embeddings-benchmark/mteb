# SPDX-License-Identifier: Apache-2.0
# This license covers this MTEB implementation. The separately downloaded
# PlatonicGram weights retain their upstream MITNC-1.0 license.

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from PIL.Image import Image
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType


def _unit(rows: np.ndarray) -> np.ndarray:
    return np.asarray(
        rows / np.maximum(1e-10, np.linalg.norm(rows, axis=1, keepdims=True))
    )


@lru_cache(maxsize=128)
def _resize_matrix(source: int, target: int, shrink: bool) -> np.ndarray:
    # The model uses area integration to shrink and bilinear interpolation to enlarge.
    grid = np.arange(source)[None, :]
    pixels = np.arange(target)[:, None]
    if shrink:
        lo = pixels * source / target
        hi = (pixels + 1) * source / target
        overlap = np.minimum(hi, grid + 1) - np.maximum(lo, grid)
        weights = np.maximum(0.0, overlap) * target / source
    else:
        centers = np.clip((pixels + 0.5) * source / target - 0.5, 0, source - 1)
        weights = np.maximum(0.0, 1.0 - np.abs(centers - grid))
    return np.asarray(weights, dtype=np.float32)


def _raster(image: Image) -> np.ndarray:
    x = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    y, z = np.nonzero(x > 0.2)
    canvas = np.zeros((20, 20), dtype=np.float32)
    if not y.size:
        return canvas
    crop = x[y.min() : y.max() + 1, z.min() : z.max() + 1]
    scale = 15 / max(crop.shape)
    h, w = (max(1, round(n * scale)) for n in crop.shape)
    top, left = (20 - h) // 2, (20 - w) // 2
    a = _resize_matrix(crop.shape[0], h, scale < 1)
    b = _resize_matrix(crop.shape[1], w, scale < 1)
    canvas[top : top + h, left : left + w] = a @ (crop @ b.T)
    return canvas


class PlatonicGramDigits(AbsEncoder):
    """Closed-set transfer for isolated handwritten digits.

    Text selects one of ten supervised UCI class centroids. All digit classes
    were seen during training. This model cannot embed arbitrary language.
    """

    def __init__(self, model_name: str, revision: str, **kwargs: Any) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from torch import nn

        path = hf_hub_download(model_name, filename="model.npz", revision=revision)
        with torch.random.fork_rng(devices=[]):
            layers: list[nn.Module] = []
            for i, (cin, cout) in enumerate(
                ((1, 16), (16, 16), (16, 32), (32, 32), (32, 48))
            ):
                layers.extend(
                    (
                        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                        nn.BatchNorm2d(cout),
                        nn.ReLU(),
                    )
                )
                if i in {1, 3}:
                    layers.append(nn.MaxPool2d(2))
            self.stem = (
                nn.Sequential(
                    *layers,
                    nn.Flatten(),
                    nn.Linear(1200, 96, bias=False),
                    nn.BatchNorm1d(96),
                )
                .cpu()
                .eval()
            )
        with np.load(path, allow_pickle=False) as params:
            self.stem.load_state_dict(
                {
                    k: torch.from_numpy(params[f"stem.{k}"])
                    for k in self.stem.state_dict()
                }
            )
            self.keys = params["keys"]
            self.mu = params["mu"]
            self.w = params["W"]

    def _images(self, images: list[Image]) -> np.ndarray:
        import torch

        raster = np.stack([_raster(im) for im in images])[:, None]
        with torch.inference_mode():
            x = _unit(self.stem(torch.from_numpy(raster)).numpy())
        return _unit(x + _unit(x + (x - self.mu) @ self.w))

    def _labels(self, texts: list[str]) -> np.ndarray:
        # Out-of-vocabulary labels provide no digit evidence.
        out = np.zeros((len(texts), 96), dtype=np.float32)
        for i, text in enumerate(texts):
            digits = re.findall(r"(?<!\d)[0-9](?!\d)", text)
            if len(digits) == 1:
                out[i] = self.keys[int(digits[0])]
        return out

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        """Embed digit images or their label prototypes, in input order."""
        rows = []
        for batch in inputs:
            if "image" in batch:
                vectors = self._images(batch["image"])
                if "text" in batch:
                    vectors = _unit(vectors + self._labels(batch["text"]))
            elif "text" in batch:
                vectors = self._labels(batch["text"])
            else:
                raise ValueError("A digit image or text label is required")
            rows.append(vectors)
        return np.vstack(rows)


platonicgram_digits = ModelMeta(
    loader=PlatonicGramDigits,
    name="vyacheslav114514/PlatonicGram-Digits-UCI-v1",
    revision="c6f58dc2033922aa41bbe664073b2436d085f3ee",
    release_date="2026-12-27",
    languages=["eng-Latn"],
    n_parameters=156_048,
    n_embedding_parameters=960,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=96,
    license="https://huggingface.co/vyacheslav114514/PlatonicGram-Digits-UCI-v1/blob/c6f58dc2033922aa41bbe664073b2436d085f3ee/LICENSE",
    open_weights=True,
    public_training_code="https://huggingface.co/vyacheslav114514/PlatonicGram-Digits-UCI-v1/blob/c6f58dc2033922aa41bbe664073b2436d085f3ee/train.py",
    public_training_data="https://huggingface.co/vyacheslav114514/PlatonicGram-Digits-UCI-v1/blob/c6f58dc2033922aa41bbe664073b2436d085f3ee/ATTRIBUTION.md",
    framework=["NumPy", "PyTorch"],
    reference="https://huggingface.co/vyacheslav114514/PlatonicGram-Digits-UCI-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(),
    contacts=["ShiminLee"],
    modalities=["image", "text"],
)
