"""MTEB registry wrapper for the pinned MP-HDC P1/P2 profile."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models import ModelMeta
from mteb.types import OutputDType

if TYPE_CHECKING:
    import numpy as np


MODEL_REVISION = "5604c71bf79e6ba5eee951bb0b3f9f1c3e593356"


class P1P2Encoder:
    """Lazy wrapper so importing the MTEB registry needs no model extra."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from mp_hdc_inference.mteb_runtime import P1P2Encoder as RuntimeEncoder

        self._encoder = RuntimeEncoder(*args, **kwargs)

    def encode(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self._encoder.encode(*args, **kwargs)

    def __getattr__(self, name: str) -> object:
        return getattr(self._encoder, name)


mp_hdc_p1p2 = ModelMeta(
    loader=P1P2Encoder,
    name="nilmeruo/MP-HDC",
    revision=MODEL_REVISION,
    release_date="2026-12-02",
    languages=["eng-Latn"],
    n_parameters=15_023_616,
    n_embedding_parameters=13_228_544,
    memory_usage_mb=60,
    embed_dim=2048,
    max_tokens=192,
    license="cc-by-nc-nd-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    reference="https://huggingface.co/nilmeruo/MP-HDC",
    citation=None,
    similarity_fn_name="cosine",
    framework=["NumPy", "PyTorch"],
    use_instructions=False,
    training_datasets=None,
    output_dtypes=[OutputDType.FLOAT32],
    extra_requirements_groups=["mp-hdc"],
)
