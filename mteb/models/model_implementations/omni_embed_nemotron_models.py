from __future__ import annotations

from typing import Any

from mteb.models.model_meta import (
    ModelMeta,
    ScoringFunction,
)
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
)


class OmniEmbedNemotronWrapper(SentenceTransformerEncoderWrapper):
    """Thin wrapper that configures video/audio processing kwargs after loading."""

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        # fps=2: qwen-omni-utils FPS=2.0
        # https://github.com/QwenLM/Qwen2.5-Omni/blob/main/qwen-omni-utils/src/qwen_omni_utils/v2_5/vision_process.py
        fps: float | None = 2.0,
        # 64 is an mteb cap; upstream ships FPS_MAX_FRAMES=768
        max_frames: int | None = 64,
        num_frames: int | None = None,
        # 128 s: the model card sets "audio": {"max_length": 2048000}
        # https://huggingface.co/nvidia/omni-embed-nemotron-3b
        max_audio_length: int = 2_048_000,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model,
            revision=revision,
            device=device,
            fps=fps,
            max_frames=max_frames,
            num_frames=num_frames,
            max_samples=max_audio_length,
            **kwargs,
        )
        self.target_sampling_rate = self.model[
            0
        ].processor.feature_extractor.sampling_rate
        self.model[0].processing_kwargs.update(
            {
                "video": {
                    "min_pixels": 32 * 14 * 14,
                    "max_pixels": 64 * 28 * 28,
                    "do_sample_frames": False,
                },
                "audio": {"max_length": max_audio_length},
            }
        )
        # the decoder is trained bidirectional, but the remote code's
        # _update_causal_mask override is never called on transformers 5, so
        # padded batches ran causal (batched vs single cosine 0.73) while single
        # items ran bidirectional; is_causal=False selects the bidirectional mask
        for module in self.model.modules():
            if type(module).__name__ == "BidirectQwen2_5OmniThinkerTextModel":
                module.config.is_causal = False


_OMNI_EMBED_NEMOTRON_CITATION = r"""
@article{xu_omni-embed-nemotron_2025,
    title={Omni-Embed-Nemotron: A Unified Multimodal Retrieval Model for Text, Image, Audio, and Video},
    author={Xu, Mengyao and Zhou, Wenfei and Babakhin, Yauhen and Moreira, Gabriel and Ak, Ronay and Osmulski, Radek and Liu, Bo and Oldridge, Even and Schifferer, Benedikt},
    journal={arXiv preprint arXiv:2510.03458},
    year={2025}
}
"""

omni_embed_nemotron_3b = ModelMeta(
    loader=OmniEmbedNemotronWrapper,
    loader_kwargs={
        "trust_remote_code": True,
    },
    name="nvidia/omni-embed-nemotron-3b",
    revision="e0e93aaaa65d2422a8a0c1284116e71f7a0fe966",
    release_date="2025-10-01",
    languages=["eng-Latn"],
    n_parameters=4_703_464_448,
    memory_usage_mb=8971,
    max_tokens=32768,
    embed_dim=2048,
    n_embedding_parameters=311_164_928,
    license="https://huggingface.co/nvidia/omni-embed-nemotron-3b/blob/e0e93aaaa65d2422a8a0c1284116e71f7a0fe966/LICENSE",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/nvidia/omni-embed-nemotron-3b#training-dataset",
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/nvidia/omni-embed-nemotron-3b",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets={
        "HotpotQA",
        "MIRACLRetrieval",
        "NQ",
        "VidoreArxivQARetrieval",
        "VidoreDocVQARetrieval",
        "VidoreInfoVQARetrieval",
        "VidoreTabfquadRetrieval",
        "VidoreTatdqaRetrieval",
        "VidoreShiftProjectRetrieval",
        "VidoreSyntheticDocQAAIRetrieval",
        "VidoreSyntheticDocQAEnergyRetrieval",
        "VidoreSyntheticDocQAGovernmentReportsRetrieval",
        "VidoreSyntheticDocQAHealthcareIndustryRetrieval",
        # "SQuAD",  # not directly in MTEB as retrieval task
        # "Stack Exchange",  # not directly in MTEB as retrieval task
        # "DocMatix-IR",  # not in MTEB
        # "Wiki-SS-NQ",  # not in MTEB
    },
    adapted_from="Qwen/Qwen2.5-Omni-3B",
    superseded_by=None,
    modalities=["text", "image", "audio", "video"],
    model_type=["dense"],
    citation=_OMNI_EMBED_NEMOTRON_CITATION,
    # transformers>=5.21 routes inputs through Qwen2_5OmniThinkerModel, which the remote code replaces with a
    # text-only model
    extra_requirements_groups=[
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0,<5.21.0",
    ],
)
