from __future__ import annotations

from typing import TYPE_CHECKING

from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from mteb.models import SearchProtocol


def evidence_desk_loader(
    model_name: str, revision: str | None = None, *, device: str | None = None
) -> SearchProtocol:
    from evidence_desk_scifact import load_evidence_desk

    return load_evidence_desk(model_name, revision, device=device)


evidence_desk = ModelMeta(
    loader=evidence_desk_loader,
    name="LuigiFischer.me/EvidenceDesk",
    revision="jev113-uniform-v2",
    release_date="2026-12-10",
    languages=["eng-Latn"],
    model_type=["hybrid"],
    n_parameters=None,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    open_weights=False,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "API"],
    reference="https://github.com/Futoro-Ai/smartfaqs-evidence-desk",
    similarity_fn_name=None,
    use_instructions=False,
    training_datasets={"SciFact"},
    output_dtypes=None,
    extra_requirements_groups=["evidence-desk"],
)
