"""Mistral Multimodal Embed ("Clipstral"): a dual encoder for text, images and videos.

Loaded through Sentence Transformers, as in the model card. The model takes no prompts
(config_sentence_transformers.json has empty `prompts`).

The model embeds one modality at a time and refuses mixed inputs (an image plus a text in
one sample). Tasks with such inputs (BLINK, CVBench, InfoSeek, OVEN, ...) are handled by late
fusion, as the model card suggests and as the CLIP wrapper does: each modality is embedded
separately and the embeddings are averaged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
    _encode_batches,
    _postprocess_dense_embeddings,
    _setup_modality_collator,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType


def late_fusion_encode(
    encode: Callable[..., Array], batch: list[dict[str, object]], **kwargs: object
) -> Array:
    """Embed a batch of per-sample modality dicts, fusing mixed samples by averaging.

    Each modality present in the samples is encoded in its own call with `encode`
    (one single-modality dict per sample), then the embeddings of the modalities are averaged
    and L2-normalized. A batch with one modality is encoded as is.
    """
    import torch

    modalities = list(batch[0])
    per_modality = [
        encode([{m: sample[m]} for sample in batch], convert_to_tensor=True, **kwargs)
        for m in modalities
    ]
    if len(per_modality) == 1:
        return per_modality[0]
    fused = torch.stack([e.float() for e in per_modality]).mean(dim=0)
    return torch.nn.functional.normalize(fused, dim=-1)


class MistralMultimodalEncoderWrapper(SentenceTransformerEncoderWrapper):
    """Sentence Transformers wrapper that late-fuses inputs mixing several modalities."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The collator already samples the frames; sampling again indexes past them.
        self.model[0].processing_kwargs.setdefault("video", {})["do_sample_frames"] = (
            False
        )

    def encode(  # type: ignore[override]
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        """Encodes the inputs; the model has no prompts, so none is applied."""
        is_multimodal = _setup_modality_collator(
            inputs,
            supported_modalities=self.mteb_model_meta.modalities,
            fps=self.fps,
            max_frames=self.max_frames,
            num_frames=self.num_frames,
            target_sampling_rate=self.target_sampling_rate,
            max_samples=self.max_samples,
        )
        return _encode_batches(
            inputs,
            is_multimodal=is_multimodal,
            encode_function=lambda batch, prompt=None, **kw: late_fusion_encode(
                self.model.encode, batch, **kw
            ),
            prompt=None,
            modalities=self.mteb_model_meta.modalities,
            postprocess_batch=_postprocess_dense_embeddings,
            **kwargs,
        )


_CLIPSTRAL_CITATION = """
@misc{tomasini_clipstral_2026,
  archiveprefix = {arXiv},
  author = {Tomasini, Umberto and Baldassarre, Federico and Menneer, Rupert and Futeral, Matthieu and Somerville Roberts, Josselin and Andr{\\'e}, Matthieu and Thimonier, Hugo and Cha, Sean and Tep, Kilian and Gottlob, Emmanuel and Hodan, Tomas and Vaze, Sagar and others},
  eprint = {2611.40240},
  primaryclass = {cs.CV},
  title = {Clipstral: Image, Video, and Multilingual Text Embedder},
  url = {https://arxiv.org/abs/2611.40240},
  year = {2026},
}
"""

mistral_multimodal_embed_1b = ModelMeta(
    loader=MistralMultimodalEncoderWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        model_kwargs={"dtype": "bfloat16"},
        num_frames=16,
    ),
    name="mistralai/Mistral-Multimodal-Embed-1B",
    revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    release_date="2026-11-30",
    # No training languages are listed; these are the 36 XM3600 languages evaluated in the paper
    languages=[
        "ara-Arab",
        "ben-Beng",
        "ces-Latn",
        "dan-Latn",
        "deu-Latn",
        "ell-Grek",
        "eng-Latn",
        "fas-Arab",
        "fil-Latn",
        "fin-Latn",
        "fra-Latn",
        "heb-Hebr",
        "hin-Deva",
        "hrv-Latn",
        "hun-Latn",
        "ind-Latn",
        "ita-Latn",
        "jpn-Jpan",
        "kor-Hang",
        "mri-Latn",
        "nld-Latn",
        "nor-Latn",
        "pol-Latn",
        "por-Latn",
        "quz-Latn",
        "ron-Latn",
        "rus-Cyrl",
        "spa-Latn",
        "swa-Latn",
        "swe-Latn",
        "tel-Telu",
        "tha-Thai",
        "tur-Latn",
        "ukr-Cyrl",
        "vie-Latn",
        "zho-Hans",
    ],
    modalities=["text", "image", "video"],
    model_type=["dense"],
    n_parameters=1_241_620_225,
    n_embedding_parameters=234_881_024,
    memory_usage_mb=2368,
    embed_dim=1024,
    # No context limit: the configs set no maximum length, the text tower uses RoPE with no
    # position cap, and the paper reports no truncation for the model (Tab. 15)
    max_tokens=None,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "Sentence Transformers", "safetensors"],
    reference="https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    citation=_CLIPSTRAL_CITATION,
    extra_requirements_groups=[
        "image",
        "video",
        "opencv-python-headless>=4.10.0.84",
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0",
    ],
)
