from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

from .colqwen_models import _encode_colqwen_modalities, _to_pil_images

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


class OpsColQwen3Wrapper(AbsEncoder):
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

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        features = inputs.dataset.features
        if "text" in features and "image" in features:
            return self._get_embeddings(inputs, contains_text=True, contains_image=True)
        if "text" in features:
            return self.get_text_embeddings(inputs, **kwargs)
        if "image" in features:
            return self.get_image_embeddings(inputs, **kwargs)
        raise ValueError("No text or image inputs found")

    def encode_input(self, inputs: dict[str, Any]) -> torch.Tensor:
        return self.mdl(**inputs)

    def get_image_embeddings(
        self,
        images: DataLoader,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self._get_embeddings(images, contains_text=False, contains_image=True)

    def get_text_embeddings(
        self,
        texts: DataLoader,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self._get_embeddings(texts, contains_text=True, contains_image=False)

    def _get_embeddings(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        contains_text: bool,
        contains_image: bool,
    ) -> torch.Tensor:
        import torch

        contains_both = contains_text and contains_image
        if contains_both:
            progress_desc = "Encoding images+texts"
        elif contains_text:
            progress_desc = "Encoding texts"
        else:
            progress_desc = "Encoding images"

        all_embeds = []
        with torch.no_grad():
            for batch in tqdm(inputs, desc=progress_desc):
                if contains_both and len(batch["text"]) != len(batch["image"]):
                    raise ValueError(
                        "The number of texts and images must have the same length"
                    )

                modality_inputs = []
                if contains_text:
                    modality_inputs.append(
                        self.processor.process_queries(batch["text"])
                    )
                if contains_image:
                    imgs = _to_pil_images(batch["image"], self.device)
                    modality_inputs.append(self.processor.process_images(imgs))
                all_embeds.extend(
                    _encode_colqwen_modalities(
                        modality_inputs, self.encode_input, self.device
                    )
                )

        return torch.nn.utils.rnn.pad_sequence(
            all_embeds, batch_first=True, padding_value=0
        )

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
