from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.similarity_functions import _is_ragged, max_sim
from mteb.types import OutputDType

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)

# colpali_engine needs torch<2.14, which has no Python 3.15 wheels
_REQUIREMENT_GROUPS = (
    "image",
    "colpali_engine>=0.3.12; python_version < '3.15'",
)


def _unpack_batch(outs: torch.Tensor, inputs: dict[str, Any]) -> list[torch.Tensor]:
    """Move batch outputs to CPU float32, dropping intra-batch padding for multi-vector outputs."""
    import torch

    outs_cpu = outs.cpu().to(torch.float32)
    if outs_cpu.ndim == 3:
        mask = inputs.get("attention_mask")
        if (
            isinstance(mask, torch.Tensor)
            and mask.ndim == 2
            and mask.shape == outs_cpu.shape[:2]
        ):
            mask_bool = mask.cpu().bool()
            return [
                row[m] if m.any() else row[:1]
                for row, m in zip(outs_cpu, mask_bool, strict=True)
            ]
    return list(outs_cpu)


def _pack_embeddings(
    all_embeds: list[torch.Tensor],
) -> torch.Tensor | list[torch.Tensor]:
    """Keep variable-length multi-vector token tensors unpadded; stack single-vector ones."""
    import torch

    if all_embeds and all_embeds[0].ndim == 2:
        return all_embeds
    return torch.stack(all_embeds)


def _is_multi_vector(a: Array | Sequence[Array], b: Array | Sequence[Array]) -> bool:
    return (
        _is_ragged(a)
        or _is_ragged(b)
        or getattr(a, "ndim", None) == 3
        or getattr(b, "ndim", None) == 3
    )


class ColPaliEngineWrapper(AbsEncoder):
    """Base wrapper for `colpali_engine` models. Adapted from https://github.com/illuin-tech/colpali/tree/bebcdd6715dba42624acd8d7f7222a16a5daf848/colpali_engine/models"""

    def __init__(
        self,
        model_name: str,
        model_class: type,
        processor_class: type,
        revision: str | None = None,
        device: str | None = None,
        query_prefix: str | None = None,
        base_revision: str | None = None,
        **kwargs: Any,
    ):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load model. For a LoRA adapter, `revision` pins the adapter; the base model named in
        # its adapter_config.json is loaded at `base_revision` (the Hub's main branch if None).
        self.mdl = model_class.from_pretrained(
            model_name,
            device_map=self.device,
            revision=base_revision,
            adapter_kwargs={"revision": revision},
            **kwargs,
        )
        self.mdl.eval()

        # Load processor
        self.processor = processor_class.from_pretrained(model_name, revision=revision)
        if query_prefix is not None:
            self.processor.query_prefix = query_prefix

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | list[torch.Tensor]:
        import torch

        text_embeddings = None
        image_embeddings = None
        if "text" in inputs.dataset.features:
            text_embeddings = self.get_text_embeddings(inputs, **kwargs)
        if "image" in inputs.dataset.features:
            image_embeddings = self.get_image_embeddings(inputs, **kwargs)

        if text_embeddings is not None and image_embeddings is not None:
            if len(text_embeddings) != len(image_embeddings):
                raise ValueError(
                    "The number of texts and images must have the same length"
                )
            if isinstance(text_embeddings, list) or isinstance(image_embeddings, list):
                return [
                    torch.cat([t, im], dim=0)
                    for t, im in zip(text_embeddings, image_embeddings, strict=True)
                ]
            return torch.cat([text_embeddings, image_embeddings], dim=1)
        if text_embeddings is not None:
            return text_embeddings
        if image_embeddings is not None:
            return image_embeddings
        raise ValueError

    def encode_input(self, inputs: dict[str, Any]) -> torch.Tensor:
        return self.mdl(**inputs)

    def get_image_embeddings(
        self,
        images: DataLoader[BatchedInput],
        batch_size: int = 32,
        **kwargs: Any,
    ) -> torch.Tensor | list[torch.Tensor]:
        import torch
        import torchvision.transforms.functional as F
        from PIL import Image

        all_embeds = []

        with torch.no_grad():
            for batch in tqdm(images, desc="Encoding images"):
                # batch may be list of tensors or PIL
                imgs = [
                    F.to_pil_image(b.to(self.device))
                    if not isinstance(b, Image.Image)
                    else b
                    for b in batch["image"]
                ]
                inputs = self.processor.process_images(imgs)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outs = self.encode_input(inputs)
                all_embeds.extend(_unpack_batch(outs, inputs))

        return _pack_embeddings(all_embeds)

    def get_text_embeddings(
        self,
        texts: DataLoader[BatchedInput],
        batch_size: int = 32,
        **kwargs: Any,
    ) -> torch.Tensor | list[torch.Tensor]:
        import torch

        all_embeds = []
        with torch.no_grad():
            for batch in tqdm(texts, desc="Encoding texts"):
                batch = [  # noqa: PLW2901
                    self.processor.query_prefix
                    + t
                    + self.processor.query_augmentation_token * 10
                    for t in batch["text"]
                ]
                inputs = self.processor.process_texts(batch)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outs = self.encode_input(inputs)
                all_embeds.extend(_unpack_batch(outs, inputs))

        return _pack_embeddings(all_embeds)

    def get_fused_embeddings(
        self,
        texts: list[str] | None = None,
        images: list[Image.Image] | DataLoader | None = None,
        *,
        task_name: str | None = None,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        fusion_mode: str = "sum",
        **kwargs: Any,
    ):
        raise NotImplementedError(
            "Fused embeddings are not supported yet. Please use get_text_embeddings or get_image_embeddings."
        )

    def similarity(
        self, a: Array | Sequence[Array], b: Array | Sequence[Array]
    ) -> torch.Tensor:
        if _is_multi_vector(a, b):
            return max_sim(a, b)
        return self.processor.score(a, b, device=self.device)


class ColPaliWrapper(ColPaliEngineWrapper):
    """Wrapper for ColPali models."""

    def __init__(
        self,
        model_name: str = "vidore/colpali-v1.3",
        revision: str | None = None,
        device: str | None = None,
        query_prefix: str = "Query: ",
        **kwargs: Any,
    ):
        from colpali_engine.models import ColPali, ColPaliProcessor

        super().__init__(
            model_name=model_name,
            model_class=ColPali,
            processor_class=ColPaliProcessor,
            revision=revision,
            device=device,
            query_prefix=query_prefix,
            **kwargs,
        )


COLPALI_CITATION = """
@inproceedings{faysse_colpali_2025,
  archiveprefix = {arXiv},
  author = {Manuel Faysse and Hugues Sibille and Tony Wu and Bilel Omrani and Gautier Viaud and CELINE HUDELOT and Pierre Colombo},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2407.01449},
  title = {ColPali: Efficient Document Retrieval with Vision Language Models},
  url = {https://openreview.net/forum?id=ogjBpZ8uSi},
  year = {2025},
}"""

COLPALI_TRAINING_DATA = {
    # from https://huggingface.co/datasets/vidore/colpali_train_set
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreArxivQARetrieval",
}

colpali_v1_1 = ModelMeta(
    loader=ColPaliWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.FLOAT16,
    ),
    name="vidore/colpali-v1.1",
    model_type=["late-interaction"],
    languages=["eng-Latn"],
    revision="a0f15e3bcf97110e7ac1bb4be4bcd30eeb31992a",
    release_date="2024-08-21",
    modalities=["image", "text"],
    n_parameters=2_920_000_000,
    n_embedding_parameters=None,
    memory_usage_mb=4700,
    max_tokens=16384,
    embed_dim=128,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/illuin-tech/colpali",
    public_training_data="https://huggingface.co/datasets/vidore/colpali_train_set",
    framework=["ColPali", "safetensors"],
    reference="https://huggingface.co/vidore/colpali-v1.1",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,
    training_datasets=COLPALI_TRAINING_DATA,
    citation=COLPALI_CITATION,
    extra_requirements_groups=_REQUIREMENT_GROUPS,
)

colpali_v1_2 = ModelMeta(
    loader=ColPaliWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.FLOAT16,
    ),
    name="vidore/colpali-v1.2",
    model_type=["late-interaction"],
    languages=["eng-Latn"],
    revision="6b89bc63c16809af4d111bfe412e2ac6bc3c9451",
    release_date="2024-08-26",
    modalities=["image", "text"],
    n_parameters=2_920_000_000,
    n_embedding_parameters=None,
    memory_usage_mb=4700,
    max_tokens=16384,
    embed_dim=128,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/illuin-tech/colpali",
    public_training_data="https://huggingface.co/datasets/vidore/colpali_train_set",
    framework=["ColPali", "safetensors"],
    reference="https://huggingface.co/vidore/colpali-v1.2",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,
    training_datasets=COLPALI_TRAINING_DATA,
    citation=COLPALI_CITATION,
    extra_requirements_groups=_REQUIREMENT_GROUPS,
)

colpali_v1_3 = ModelMeta(
    loader=ColPaliWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.FLOAT16,
    ),
    name="vidore/colpali-v1.3",
    model_type=["late-interaction"],
    languages=["eng-Latn"],
    revision="1b5c8929330df1a66de441a9b5409a878f0de5b0",
    release_date="2024-11-01",
    modalities=["image", "text"],
    n_parameters=2_920_000_000,
    n_embedding_parameters=None,
    memory_usage_mb=4700,
    max_tokens=16384,
    embed_dim=128,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/illuin-tech/colpali",
    public_training_data="https://huggingface.co/datasets/vidore/colpali_train_set",
    framework=["ColPali", "safetensors"],
    reference="https://huggingface.co/vidore/colpali-v1.3",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,
    training_datasets=COLPALI_TRAINING_DATA,
    citation=COLPALI_CITATION,
    extra_requirements_groups=_REQUIREMENT_GROUPS,
)
