from __future__ import annotations

from typing import Any

import numpy as np

from mteb.models.modality_collators import VideoCollator
from mteb.models.model_implementations.wave_models import (
    WAVE_MODEL,
    WAVE_REVISION,
    WaveWrapper,
    load_wave_backbone,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction


class OmniRetrieverWrapper(WaveWrapper):
    """MTEB wrapper for OmniRetriever-7B (LoRA adapter on the WAVE-7B backbone).

    OmniRetriever-7B is published as a PEFT adapter only. The backbone
    (``tsinghua-ee/WAVE-7B``) is loaded as in :class:`WaveWrapper`; the
    adapter's ``modules_to_save`` (``classify_linear``, ``beats_ln``,
    ``beats_proj``) are restored by stock ``PeftModel.from_pretrained``; the
    saved key layout is exactly what PEFT emits and re-maps on load.

    Unlike WAVE, every input (text-only included) is embedded through the
    user-turn prompt and the all-layer ``classify_linear`` fusion head, the
    default prompt is always "Please describe the video.", audio is centre
    cropped or zero-padded to 8 s, and video uses 8 uniformly sampled frames at
    a fixed 50176 pixels.

    Prompt layout follows the official training pipeline
    (``training/qwenvl/data/data_qwen.py``); audio and frame sampling follow the
    official evaluation pipeline (``src/omniretriever/data/media.py``) in
    https://github.com/yunzeliu/Omni-Retriever.
    """

    # 8 s, centre-cropped or zero-padded: DEFAULT_AUDIO_DURATION_SEC=8
    # https://github.com/yunzeliu/Omni-Retriever/blob/main/src/omniretriever/models/loader.py
    AUDIO_SEC = 8
    AUDIO_PROMPT = WaveWrapper.VIDEO_PROMPT
    TEXT_ONLY_LABEL_PATH = False

    def __init__(
        self,
        model_name: str,
        revision: str,
        *,
        base_model_name_or_path: str = WAVE_MODEL,
        base_model_revision: str = WAVE_REVISION,
        device: str | None = None,
        # 8 frames: DEFAULT_VIDEO_FRAMES=8
        # https://github.com/yunzeliu/Omni-Retriever/blob/main/src/omniretriever/models/loader.py
        num_frames: int = 8,
        pixels: int = 50_176,
        video_batch_size: int = 1,
        **kwargs: Any,
    ) -> None:
        import torch
        from peft import PeftModel

        backbone = load_wave_backbone(
            base_model_name_or_path, base_model_revision, torch.bfloat16, **kwargs
        )
        self._setup(
            PeftModel.from_pretrained(backbone, model_name, revision=revision),
            processor_name_or_path=base_model_name_or_path,
            processor_revision=base_model_revision,
            device=device,
            min_pixels=pixels,
            max_pixels=pixels,
            collator=VideoCollator(
                target_sampling_rate=self.AUDIO_SAMPLING_RATE,
                num_frames=num_frames,
            ),
            video_batch_size=video_batch_size,
        )

    @classmethod
    def _load_waveform(cls, audio: Any) -> np.ndarray:  # noqa: ANN401 -- AudioInputItem or dict
        """Centre-crop or zero-pad the clip to exactly ``AUDIO_SEC`` seconds."""
        target = cls.AUDIO_SEC * cls.AUDIO_SAMPLING_RATE
        waveform = np.asarray(audio["array"], dtype=np.float32)
        start = max(0, (waveform.shape[-1] - target) // 2)
        waveform = waveform[start : start + target]
        return np.pad(waveform, (0, target - waveform.shape[-1]))


_OMNIRETRIEVER_CITATION = r"""
@inproceedings{liu_omniretriever_2026,
  author = {Liu, Yunze and Wu, Chi-Hao and Zhou, Enmin and Shen, Junxiao},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/2026.emnlp-main.541},
  pages = {12455–12472},
  publisher = {Association for Computational Linguistics},
  title = {OmniRetriever: Any-to-Any Audio-Video-Text Retrieval via Fusion-as-Teacher Distillation},
  url = {https://doi.org/10.18653/2026.emnlp-main.541},
  year = {2026},
}
"""

omniretriever_7b = ModelMeta(
    loader=OmniRetrieverWrapper,
    name="YunzeLiu/OmniRetriever-7B",
    revision="99328f1c5ce88695fa7070aac5b4a817aab60698",
    release_date="2026-05-27",
    languages=["eng-Latn"],
    n_parameters=9_417_532_287,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=18703,
    max_tokens=32768,
    embed_dim=3584,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/yunzeliu/Omni-Retriever",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/YunzeLiu/OmniRetriever-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    adapted_from="tsinghua-ee/WAVE-7B",
    superseded_by=None,
    modalities=["text", "audio", "video"],
    model_type=["dense"],
    citation=_OMNIRETRIEVER_CITATION,
    # "audio" is appended automatically from `modalities`; "video" (torchcodec)
    # is not, and "omniretriever" carries peft plus the transformers pin the
    # WAVE-7B remote code needs.
    extra_requirements_groups=["omniretriever", "video"],
)
