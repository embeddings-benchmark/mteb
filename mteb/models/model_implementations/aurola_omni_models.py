from __future__ import annotations

from typing import Any

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
)

AUROLA_TRAINING_DATASETS = {
    "AudioCapsA2TRetrieval",
    "AudioCapsT2ARetrieval",
    "ClothoA2TRetrieval",
    "ClothoT2ARetrieval",
}


class AuroLAOmniWrapper(SentenceTransformerEncoderWrapper):
    """Sets AuroLA's video and audio limits, which the generic wrapper leaves open."""

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        # fps=1 and max_pixels=64*28*28: the model card's video example
        # https://huggingface.co/Jazzcharles/AuroLA-Omni-3B/blob/main/README.md
        fps: float | None = 1.0,
        # 64 is an mteb cap; the checkpoint's video config allows max_frames=768
        max_frames: int | None = 64,
        num_frames: int | None = None,
        # 300 s at 16 kHz: chunk_length=300
        # https://huggingface.co/Jazzcharles/AuroLA-Omni-3B/blob/main/preprocessor_config.json
        max_samples: int | None = 4_800_000,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model,
            revision=revision,
            device=device,
            fps=fps,
            max_frames=max_frames,
            num_frames=num_frames,
            max_samples=max_samples,
            **kwargs,
        )
        self.target_sampling_rate = self.model[
            0
        ].processor.feature_extractor.sampling_rate
        # the card caps video only; images keep the checkpoint's own limit
        self.model[0].processing_kwargs.update(
            {
                "video": {
                    "max_pixels": 64 * 28 * 28,
                    "do_sample_frames": False,
                    "fps": 1.0,
                }
            }
        )


_AUROLA_CITATION = r"""
@inproceedings{xu_re-purposing_2026,
  author = {Xu, Jilan and Thomé, Carl and Horak, Danijela and Xie, Weidi and Zisserman, Andrew},
  booktitle = {2026 IEEE International Conference on Content-Based Multimedia Indexing (CBMI)},
  doi = {10.1109/cbmi70236.2026.11808323},
  month = {Oct},
  pages = {1–8},
  publisher = {IEEE},
  title = {Re-purposing Multimodal Large Language Models for Audio-Text Retrieval},
  url = {https://doi.org/10.1109/cbmi70236.2026.11808323},
  year = {2026},
}
"""

aurola_omni_7b = ModelMeta(
    loader=AuroLAOmniWrapper,
    loader_kwargs={
        "trust_remote_code": True,
        "model_kwargs": {
            "torch_dtype": "bfloat16",
        },
    },
    name="Jazzcharles/AuroLA-Omni-7B",
    revision="414ec2ae4f35782a019fff87c80db6a19d347bc4",
    release_date="2026-08-23",
    languages=["eng-Latn"],
    n_parameters=8_928_961_024,
    n_embedding_parameters=543_570_944,
    memory_usage_mb=17_030,
    max_tokens=32768,
    embed_dim=3584,
    license="not specified",
    open_weights=True,
    public_training_code="https://github.com/Jazzcharles/AuroLA",
    public_training_data="https://github.com/Jazzcharles/AuroLA",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/Jazzcharles/AuroLA-Omni-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=AUROLA_TRAINING_DATASETS,
    adapted_from="Qwen/Qwen2.5-Omni-7B",
    superseded_by=None,
    modalities=["text", "image", "audio", "video"],
    model_type=["dense"],
    citation=_AUROLA_CITATION,
    extra_requirements_groups=["sentence-transformers>=5.4.0", "transformers>=5.3.0"],
)

aurola_omni_3b = ModelMeta(
    loader=AuroLAOmniWrapper,
    loader_kwargs={
        "trust_remote_code": True,
        "model_kwargs": {
            "torch_dtype": "bfloat16",
        },
    },
    name="Jazzcharles/AuroLA-Omni-3B",
    revision="a1916873e5c12204f843ceea1f74e3aafa9bc93a",
    release_date="2026-08-23",
    languages=["eng-Latn"],
    n_parameters=4_702_358_528,
    n_embedding_parameters=310_611_968,
    memory_usage_mb=8_969,
    max_tokens=32768,
    embed_dim=2048,
    license="not specified",
    open_weights=True,
    public_training_code="https://github.com/Jazzcharles/AuroLA",
    public_training_data="https://github.com/Jazzcharles/AuroLA",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/Jazzcharles/AuroLA-Omni-3B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=AUROLA_TRAINING_DATASETS,
    adapted_from="Qwen/Qwen2.5-Omni-3B",
    superseded_by=None,
    modalities=["text", "image", "audio", "video"],
    model_type=["dense"],
    citation=_AUROLA_CITATION,
    extra_requirements_groups=["sentence-transformers>=5.4.0", "transformers>=5.3.0"],
)
