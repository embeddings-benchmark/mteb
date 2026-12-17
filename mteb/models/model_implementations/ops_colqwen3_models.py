from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

from .colqwen_models import ColQwen3_5Wrapper

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader


class OpsColQwen3Wrapper(ColQwen3_5Wrapper):
    """Wrapper for OpsColQwen3 model."""

    def __init__(
        self,
        model_name: str = "OpenSearch-AI/Ops-Colqwen3-4B",
        revision: str | None = None,
        device: str | None = None,
        attn_implementation: str | None = None,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ):
        import torch
        from transformers import AutoModel, AutoProcessor
        from transformers.utils.import_utils import is_flash_attn_2_available

        if attn_implementation is None:
            attn_implementation = (
                "flash_attention_2" if is_flash_attn_2_available() else None
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.mdl = AutoModel.from_pretrained(
            model_name,
            device_map=self.device,
            attn_implementation=attn_implementation,
            revision=revision,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        self.mdl.eval()

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )

    def encode_input(self, inputs: dict[str, Any]) -> torch.Tensor:
        return self.mdl(**inputs)

    def get_image_embeddings(
        self,
        images: DataLoader,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.get_fused_embeddings(images, modalities=["image"], **kwargs)

    def get_text_embeddings(
        self,
        texts: DataLoader,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.get_fused_embeddings(texts, modalities=["text"], **kwargs)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.processor.score_multi_vector(a, b, device=self.device)


OPS_COLQWEN3_TRAINING_DATA = {
    "VDRMultilingualRetrieval",
    # from https://huggingface.co/datasets/vidore/colpali_train_set
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreArxivQARetrieval",
    "docmatix-ir",
    "HotpotQA",
    "FEVER",
    "NQ",
    "MIRACLRetrieval",
    "WebInstructSub",  # MathStackExchange and ScienceStackExchange only
    "MrTyDi",
}

multilingual_langs = [
    "afr-Latn",
    "ara-Arab",
    "aze-Latn",
    "bel-Cyrl",
    "bul-Cyrl",
    "ben-Beng",
    "cat-Latn",
    "ceb-Latn",
    "ces-Latn",
    "cym-Latn",
    "dan-Latn",
    "deu-Latn",
    "ell-Grek",
    "eng-Latn",
    "spa-Latn",
    "est-Latn",
    "eus-Latn",
    "fas-Arab",
    "fin-Latn",
    "fra-Latn",
    "glg-Latn",
    "guj-Gujr",
    "heb-Hebr",
    "hin-Deva",
    "hrv-Latn",
    "hat-Latn",
    "hun-Latn",
    "hye-Armn",
    "ind-Latn",
    "isl-Latn",
    "ita-Latn",
    "jpn-Jpan",
    "jav-Latn",
    "kat-Geor",
    "kaz-Cyrl",
    "khm-Khmr",
    "kan-Knda",
    "kor-Hang",
    "kir-Cyrl",
    "lao-Laoo",
    "lit-Latn",
    "lav-Latn",
    "mkd-Cyrl",
    "mal-Mlym",
    "mon-Cyrl",
    "mar-Deva",
    "msa-Latn",
    "mya-Mymr",
    "nep-Deva",
    "nld-Latn",
    "nor-Latn",
    "nob-Latn",
    "nno-Latn",
    "pan-Guru",
    "pol-Latn",
    "por-Latn",
    "que-Latn",
    "ron-Latn",
    "rus-Cyrl",
    "sin-Sinh",
    "slk-Latn",
    "slv-Latn",
    "swa-Latn",
    "tam-Taml",
    "tel-Telu",
    "tha-Thai",
    "tgl-Latn",
    "tur-Latn",
    "ukr-Cyrl",
    "urd-Arab",
    "vie-Latn",
    "yor-Latn",
    "zho-Hans",
]


ops_colqwen3_4b = ModelMeta(
    loader=OpsColQwen3Wrapper,
    name="OpenSearch-AI/Ops-Colqwen3-4B",
    loader_kwargs=dict(dtype=OutputDType.FLOAT16, trust_remote_code=True),
    languages=multilingual_langs,
    revision="4894b7d451ff33981650acc693bb482dbef302d3",
    release_date="2026-01-24",
    modalities=["image", "text"],
    n_parameters=4_800_000_000,
    n_embedding_parameters=388956160,
    memory_usage_mb=9206,
    max_tokens=32768,
    embed_dim=2560,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/illuin-tech/colpali",
    public_training_data=None,
    framework=["PyTorch"],
    reference="https://huggingface.co/OpenSearch-AI/Ops-Colqwen3-4B",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,
    training_datasets=OPS_COLQWEN3_TRAINING_DATA,
    model_type=["late-interaction"],
)
