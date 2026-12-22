"""Dense NGNN ridge projection of OpenAI text-embedding-3-large."""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.model_implementations.openai_models import OpenAIModel
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import BatchedInput

PROJECTION_SHA256 = "ce6f148e6c7c6241ccf7a2329042e8fbf8ed6716638a45f25770ac9af416627b"


class NgnnEncoder(OpenAIModel):
    """Project normalized 3072D vectors using a fixed FineWeb dictionary."""

    def __init__(
        self, model_name: str, revision: str, *, device: str | None = None
    ) -> None:
        from pathlib import Path

        from huggingface_hub import hf_hub_download
        from openai import OpenAI

        path = hf_hub_download(model_name, "projection.npy", revision=revision)
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != PROJECTION_SHA256:
            raise ValueError("NGNN projection checksum mismatch")
        self.projection = np.load(BytesIO(data), allow_pickle=False)
        super().__init__(
            "text-embedding-3-large",
            max_tokens=8191,
            client=OpenAI(base_url="https://api.openai.com/v1"),
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        **kwargs: Any,
    ) -> NDArray[np.float32]:
        """Preserve empty rows and normalize each input independently."""
        # Keep each request below the provider's token limit even at 8191 tokens per row.
        kwargs["batch_size"] = min(kwargs.get("batch_size") or 32, 32)
        rows = np.asarray(
            super().encode(inputs, task_metadata=task_metadata, **kwargs),
            dtype=np.float64,
        )
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        rows /= np.where(norms > 0, norms, 1)
        return (rows.astype(np.float32) @ self.projection).astype(np.float32)


ngnn_general_encoder = ModelMeta(
    name="steffen-negabo/ngnn-general-encoder-v2",
    revision="b2d67697a07e5cebd3a75a3f26e798aab93b7a7f",
    loader=NgnnEncoder,
    release_date="2026-12-16",
    languages=["eng-Latn"],
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    max_tokens=8191,
    embed_dim=512,
    license="mit",
    open_weights=False,
    public_training_code=None,
    public_training_data=None,
    framework=["API", "NumPy"],
    reference="https://github.com/steffen181/frozen-ngnn-api-modesl/tree/main/v2",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    adapted_from="openai/text-embedding-3-large",
    modalities=["text"],
    model_type=["dense"],
    contacts=["steffen181"],
    extra_requirements_groups=["openai"],
)
