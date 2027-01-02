"""Supervised FiQA retrieval with RivalSearch R339.

Install the pinned source release and prepare its three external checkpoints
and training-title bank as described on the model card. The ranking weights
are public. For prior use of test feedback see MTEB discussion #6590.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from mteb.models.models_protocols import SearchProtocol

_REVISION = "7eeb75a28c922a9591b679a94498d26ad0970e64"
_PACKAGE_VERSION = "0.1.0rc1"
_CARD = f"https://github.com/YoungChow9/RivalSearch-R339/tree/{_REVISION}"


def load_rival_search(
    model_name: str,
    *,
    revision: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> SearchProtocol:
    """Load the supervised search pipeline with an explicit GPU allocation."""
    if model_name != "YoungChow9/RivalSearch-R339" or revision != _REVISION:
        raise ValueError("Unexpected RivalSearch revision")
    if device is not None and str(device) != "cuda":
        raise ValueError("Use CUDA_VISIBLE_DEVICES to assign the GPU list")
    if kwargs:
        raise ValueError("The fixed evaluation recipe accepts no model overrides")
    try:
        installed = version("youngchow9-rivalsearch")
    except PackageNotFoundError as exc:
        raise ImportError(f"Install the source release described at {_CARD}") from exc
    if installed != _PACKAGE_VERSION:
        raise ValueError(f"Install the requested RivalSearch version from {_CARD}")

    from rival_search import load

    return load()


rival_search_r339 = ModelMeta(
    loader=load_rival_search,
    name="YoungChow9/RivalSearch-R339",
    revision=_REVISION,
    extra_requirements_groups=[
        "numpy>=1.26,<2",
        "torch>=2.7.0a0,<2.8",
        "transformers==4.57.3",
    ],
    languages=["eng-Latn"],
    training_datasets={"FiQA2018"},
    framework=["PyTorch"],
    model_type=["hybrid"],
    modalities=["text"],
    release_date="2026-12-30",
    n_parameters=None,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=f"{_CARD}#scope-and-distribution",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/fiqa",
    similarity_fn_name=None,
    use_instructions=True,
    reference=_CARD,
    output_dtypes=None,
)
