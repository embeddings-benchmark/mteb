import logging
from typing import Any

from mteb.models.model_meta import ModelMeta
from mteb.types import OutputDType

from .colpali_models import (
    COLPALI_CITATION,
    COLPALI_TRAINING_DATA,
    ColPaliEngineWrapper,
)

logger = logging.getLogger(__name__)


class ColSmolWrapper(ColPaliEngineWrapper):
    """Wrapper for ColQwen2 model."""

    def __init__(
        self,
        model_name: str = "vidore/colqwen2-v1.0",
        revision: str | None = None,
        device: str | None = None,
        attn_implementation: str | None = None,
        query_prefix: str = "Query: ",
        **kwargs: Any,
    ):
        from colpali_engine.models import ColIdefics3, ColIdefics3Processor
        from transformers.utils.import_utils import is_flash_attn_2_available

        if attn_implementation is None:
            attn_implementation = (
                "flash_attention_2" if is_flash_attn_2_available() else "default"
            )

        super().__init__(
            model_name=model_name,
            model_class=ColIdefics3,
            processor_class=ColIdefics3Processor,
            revision=revision,
            device=device,
            query_prefix=query_prefix,
            **kwargs,
        )


colsmol_256m = ModelMeta(
    loader=ColSmolWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.FLOAT16,
    ),
    name="vidore/colSmol-256M",
    model_type=["late-interaction"],
    languages=["eng-Latn"],
    revision="a59110fdf114638b8018e6c9a018907e12f14855",
    release_date="2025-01-22",
    modalities=["image", "text"],
    n_parameters=256_000_000,
    n_embedding_parameters=None,
    memory_usage_mb=800,
    max_tokens=8192,
    embed_dim=128,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/illuin-tech/colpali",
    public_training_data="https://huggingface.co/datasets/vidore/colpali_train_set",
    framework=["ColPali", "safetensors"],
    reference="https://huggingface.co/vidore/colSmol-256M",
    similarity_fn_name="MaxSim",
    use_instructions=True,
    training_datasets=COLPALI_TRAINING_DATA,
    citation=COLPALI_CITATION,
    # colpali_engine needs torch<2.14, which has no Python 3.15 wheels
    extra_requirements_groups=["colpali_engine>=0.3.12; python_version < '3.15'"],
)

colsmol_500m = ModelMeta(
    loader=ColSmolWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.FLOAT16, attn_implementation="flash_attention_2"
    ),
    name="vidore/colSmol-500M",
    model_type=["late-interaction"],
    languages=["eng-Latn"],
    revision="1aa9325cba7ed2b3b9b97ede4d55026322504902",
    release_date="2025-01-22",
    modalities=["image", "text"],
    n_parameters=500_000_000,
    n_embedding_parameters=None,
    memory_usage_mb=1200,
    max_tokens=8192,
    embed_dim=128,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/illuin-tech/colpali",
    public_training_data="https://huggingface.co/datasets/vidore/colpali_train_set",
    framework=["ColPali", "safetensors"],
    reference="https://huggingface.co/vidore/colSmol-500M",
    similarity_fn_name="MaxSim",
    use_instructions=True,
    training_datasets=COLPALI_TRAINING_DATA,
    citation=COLPALI_CITATION,
    extra_requirements_groups=["colpali_engine>=0.3.12; python_version < '3.15'"],
)
