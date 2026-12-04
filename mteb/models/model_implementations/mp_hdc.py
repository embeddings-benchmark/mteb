"""Candidate MTEB registry metadata for the evaluated P1/P2-only profile."""

from mteb.models import ModelMeta
from mteb.types import OutputDType

from .mp_hdc_p1p2_runtime import MODEL_NAME, MODEL_REVISION, P1P2Encoder

mp_hdc_p1p2 = ModelMeta(
    loader=P1P2Encoder,
    name=MODEL_NAME,
    revision=MODEL_REVISION,
    release_date="2026-12-02",
    languages=["eng-Latn"],
    n_parameters=15_023_616,
    memory_usage_mb=60,
    embed_dim=2048,
    max_tokens=192,
    license="cc-by-nc-nd-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    reference=None,
    citation=None,
    similarity_fn_name="cosine",
    framework=["NumPy", "PyTorch"],
    use_instructions=False,
    training_datasets=None,
    output_dtypes=[OutputDType.FLOAT32],
    extra_requirements_groups=["mp-hdc"],
)

