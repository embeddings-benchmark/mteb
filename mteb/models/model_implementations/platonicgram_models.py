# SPDX-License-Identifier: Apache-2.0
# This license covers this MTEB implementation. The separately downloaded
# PlatonicGram weights retain their upstream MITNC-1.0 license.

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType


def _pieces(text: str, side: int) -> Iterator[str]:
    if side:
        text = re.sub(r"[0-9]", "1", re.sub(r"[\[\]@/\\H]", "", text))
    else:
        text = re.split(r"\bis\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
        text = re.sub(r"[^a-z]+", " ", text.lower()).strip()
    text = f"^{text}$"
    for width in range(2 - side, 9 - side):
        for start in range(len(text) - width + 1):
            yield text[start : start + width]


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


class PlatonicGramEncoder(AbsEncoder):
    """Character projections for matching English chemical names to SMILES."""

    def __init__(self, model_name: str, revision: str, **kwargs: Any) -> None:
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download(model_name, filename="model.npz", revision=revision)
        with np.load(weights, allow_pickle=False) as data:
            self.vocabs = [
                {piece: i for i, piece in enumerate(data[key].tolist())}
                for key in ("v0", "v1")
            ]
            self.projections = (data["W0"], data["W1"])
            self.mu = data["mu"]
            self.w = data["W"]

    def _batch(self, texts: list[str]) -> np.ndarray:
        from scipy.sparse import csr_matrix

        # The released encoder chooses its tower from the string alone, even for
        # ambiguous names. See https://github.com/ShiminLee/PlatonicGram-SMILES-v1
        sides = np.array([re.search(r"[a-z]{2,}|\s", s) is None for s in texts])
        output = np.zeros((len(texts), 192), dtype=np.float32)
        for side, vocab in enumerate(self.vocabs):
            rows = np.flatnonzero(sides == side)
            if not rows.size:
                continue
            indices: list[int] = []
            ptr = [0]
            for i in rows:
                indices.extend(vocab[g] for g in _pieces(texts[i], side) if g in vocab)
                ptr.append(len(indices))
            counts = csr_matrix(
                (np.ones(len(indices), dtype=np.float32), indices, ptr),
                shape=(len(rows), len(vocab)),
            )
            counts.sum_duplicates()
            np.sqrt(counts.data, out=counts.data)
            output[rows] = _normalize(counts @ self.projections[side])
        active = sides & (np.linalg.norm(output, axis=1) > 1e-7)
        x = output[active]
        output[active] = _normalize(x + _normalize(x + (x - self.mu) @ self.w))
        return output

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
        return np.vstack([self._batch(list(batch["text"])) for batch in inputs])


platonicgram_smiles = ModelMeta(
    loader=PlatonicGramEncoder,
    name="vyacheslav114514/PlatonicGram-SMILES-v1",
    revision="2a1e83a5a785ed5d91f55af568fc848f1c376f00",
    release_date="2026-12-27",
    languages=["eng-Latn"],
    n_parameters=958_464,
    n_embedding_parameters=921_600,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=192,
    license="https://github.com/ShiminLee/PlatonicGram-SMILES-v1/blob/v1.0.0/LICENSE",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC",
    framework=["NumPy"],
    reference="https://huggingface.co/vyacheslav114514/PlatonicGram-SMILES-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(),
    contacts=["ShiminLee"],
)
