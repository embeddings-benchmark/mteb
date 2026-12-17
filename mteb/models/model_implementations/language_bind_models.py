from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import (
    AudioCollator,
    VideoCollator,
    fixed_numpy_seed,
)

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType
    from mteb.types._encoder_io import AudioInput, ImageInput, TextInput, VideoInput


# LanguageBind expects audio sampled at 16 kHz (its audio mel-spectrogram pipeline).
# 16 kHz: vision_config.audio_sample_rate
# https://huggingface.co/LanguageBind/LanguageBind_Audio_FT/blob/main/config.json
_LANGUAGE_BIND_AUDIO_SR = 16000

_LANGUAGEBIND_SHIM_APPLIED: list[bool] = []


def _apply_languagebind_compat() -> None:
    """Install the one compatibility shim LanguageBind's deps still need.

    pytorchvideo 0.1.5 imports ``torchvision.transforms.functional_tensor``,
    which was removed in torchvision 0.17. Alias it to the current functional
    module so ``import languagebind`` succeeds on modern torchvision.
    """
    if _LANGUAGEBIND_SHIM_APPLIED:
        return
    import sys

    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ImportError:
        import torchvision.transforms.functional as _tv_functional

        sys.modules["torchvision.transforms.functional_tensor"] = _tv_functional
    _LANGUAGEBIND_SHIM_APPLIED.append(True)


class _LanguageBindBase(AbsEncoder):
    """Shared text-encoding logic for the LanguageBind modality wrappers.

    Subclasses load their own modality-specific checkpoint into ``self.model``
    (with a paired ``self.tokenizer``) and implement the modality-specific
    ``get_*_embeddings`` plus ``encode`` methods. The text tower is the same
    OpenCLIP encoder across all LanguageBind variants, so the tokenization
    and text-projection path lives here.

    Note: a working FFmpeg installation is also required for video tasks.
    """

    model: Any
    tokenizer: Any
    device: str

    def _tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        # max_length=77 is the OpenCLIP / CLIP tokenizer default context length
        # that LanguageBind inherits from its OpenCLIP base.
        tokens = self.tokenizer(
            texts,
            max_length=77,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in tokens.items()}

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        prompt_type: PromptType | None = None,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        """Get text embeddings aligned to the LanguageBind joint space."""
        import torch

        with torch.inference_mode():
            all_embeddings = []

            for batch in tqdm(
                inputs,
                disable=not show_progress_bar,
                desc="Processing text batches",
            ):
                texts = list(batch["text"])
                tokens = self._tokenize(texts)

                with torch.autocast(
                    torch.device(self.device).type, dtype=torch.bfloat16
                ):
                    text_outputs = self.model.text_model(
                        input_ids=tokens["input_ids"],
                        attention_mask=tokens.get("attention_mask"),
                    )
                    text_embeds = self.model.text_projection(text_outputs[1])
                    text_embeds /= text_embeds.norm(dim=-1, keepdim=True)
                    all_embeddings.append(text_embeds.cpu().float().numpy())

            return np.vstack(all_embeddings)


class LanguageBindVideoWrapper(_LanguageBindBase):
    """MTEB wrapper for LanguageBind video + text.

    Video frames arrive pre-decoded via the VideoCollator. The public
    LanguageBind processor expects file paths, so we apply the processor's
    transform directly to the frame tensor and skip the file-loading step.
    """

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        revision: str | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        # 8 frames: num_frames=8
        # https://huggingface.co/LanguageBind/LanguageBind_Video_FT/blob/main/config.json
        num_frames: int | None = 8,
        max_samples: int | None = None,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        _apply_languagebind_compat()
        from languagebind import (
            LanguageBindVideo,
            LanguageBindVideoProcessor,
            LanguageBindVideoTokenizer,
        )

        self.model_name = model_name
        self.device = device
        self.fps = fps
        self.max_frames = max_frames
        self.num_frames = num_frames
        self.max_samples = max_samples
        self.sampling_rate = _LANGUAGE_BIND_AUDIO_SR

        self.model = LanguageBindVideo.from_pretrained(
            model_name, revision=revision
        ).to(self.device)
        self.model.eval()
        self.tokenizer = LanguageBindVideoTokenizer.from_pretrained(
            model_name, revision=revision
        )
        self.processor = LanguageBindVideoProcessor(self.model.config, self.tokenizer)
        # the upstream video transform flips each clip left-right at random, even
        # at inference, so the same video embedded differently on every call
        # https://github.com/PKU-YuanGroup/LanguageBind/blob/main/languagebind/video/processing_video.py
        from torchvision.transforms import Compose

        self.processor.transform = Compose(
            [
                t
                for t in self.processor.transform.transforms
                if "RandomHorizontalFlip" not in type(t).__name__
            ]
        )

    def _transform_video_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Apply LanguageBind's video transform to pre-decoded frames.

        torchcodec yields (T, C, H, W) uint8 frames; LanguageBind expects
        (C, T, H, W) float ready for the OpenCLIP visual tower.
        """
        if frames.ndim != 4:
            raise ValueError(
                f"Expected 4D video tensor (T, C, H, W); got shape {tuple(frames.shape)}"
            )
        # (T, C, H, W) -> (C, T, H, W)
        video = frames.permute(1, 0, 2, 3).float()
        return self.processor.transform(video)

    def get_video_embeddings(
        self,
        inputs: DataLoader[VideoInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        """Get video-only embeddings."""
        import torch

        with torch.inference_mode():
            all_embeddings = []
            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.sampling_rate,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
                max_samples=self.max_samples,
            )

            for batch in tqdm(
                inputs,
                disable=not show_progress_bar,
                desc="Processing video batches",
            ):
                frames_list = list(batch["video"])
                processed = torch.stack(
                    [self._transform_video_frames(frames) for frames in frames_list]
                ).to(self.device)

                with torch.autocast(
                    torch.device(self.device).type, dtype=torch.bfloat16
                ):
                    vision_outputs = self.model.vision_model(pixel_values=processed)
                    video_embeds = self.model.visual_projection(vision_outputs[1])
                    video_embeds /= video_embeds.norm(dim=-1, keepdim=True)
                    all_embeddings.append(video_embeds.cpu().float().numpy())

            return np.vstack(all_embeddings)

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
        has_text = "text" in features
        has_video = "video" in features

        embeddings = None
        if has_text:
            text_emb = self.get_text_embeddings(
                inputs, prompt_type=prompt_type, **kwargs
            )
            embeddings = text_emb if embeddings is None else embeddings + text_emb
        if has_video:
            video_emb = self.get_video_embeddings(inputs, **kwargs)
            embeddings = video_emb if embeddings is None else embeddings + video_emb

        if embeddings is not None:
            return embeddings

        raise ValueError(
            f"No supported modality found in dataset features: {list(features.keys())}"
        )


class LanguageBindAudioWrapper(_LanguageBindBase):
    """MTEB wrapper for LanguageBind audio + text."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        revision: str | None = None,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        _apply_languagebind_compat()
        from languagebind import (
            LanguageBindAudio,
            LanguageBindAudioProcessor,
            LanguageBindAudioTokenizer,
        )

        self.model_name = model_name
        self.device = device
        self.sampling_rate = _LANGUAGE_BIND_AUDIO_SR

        self.model = LanguageBindAudio.from_pretrained(
            model_name, revision=revision
        ).to(self.device)
        self.model.eval()
        self.tokenizer = LanguageBindAudioTokenizer.from_pretrained(
            model_name, revision=revision
        )
        self.processor = LanguageBindAudioProcessor(self.model.config, self.tokenizer)

    def _transform_audio(self, audio_array: np.ndarray) -> torch.Tensor:
        """Apply LanguageBind's audio transform to a raw waveform array."""
        import torch

        waveform = torch.as_tensor(audio_array, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        return self.processor.transform((waveform, self.sampling_rate))

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        """Get audio-only embeddings."""
        import torch

        with torch.inference_mode():
            all_embeddings = []
            # the fbank needs at least one 25 ms window (400 samples at 16 kHz)
            inputs.collate_fn = AudioCollator(
                target_sampling_rate=self.sampling_rate, min_samples=400
            )

            for batch in tqdm(
                inputs,
                disable=not show_progress_bar,
                desc="Processing audio batches",
            ):
                audio_arrays = [audio["array"] for audio in batch["audio"]]
                processed = []
                for a in audio_arrays:
                    # the audio processor picks random chunks of long clips
                    # https://github.com/PKU-YuanGroup/LanguageBind/blob/5be0c7821fe7fbed821ca806110767fcf79edb3c/languagebind/audio/processing_audio.py#L70-L72
                    with fixed_numpy_seed():
                        processed.append(self._transform_audio(a))
                processed = torch.stack(processed).to(self.device)

                with torch.autocast(
                    torch.device(self.device).type, dtype=torch.bfloat16
                ):
                    audio_outputs = self.model.vision_model(pixel_values=processed)
                    audio_embeds = self.model.visual_projection(audio_outputs[1])
                    audio_embeds /= audio_embeds.norm(dim=-1, keepdim=True)
                    all_embeddings.append(audio_embeds.cpu().float().numpy())

            return np.vstack(all_embeddings)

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
        has_text = "text" in features
        has_audio = "audio" in features

        embeddings = None
        if has_text:
            text_emb = self.get_text_embeddings(
                inputs, prompt_type=prompt_type, **kwargs
            )
            embeddings = text_emb if embeddings is None else embeddings + text_emb
        if has_audio:
            audio_emb = self.get_audio_embeddings(inputs, **kwargs)
            embeddings = audio_emb if embeddings is None else embeddings + audio_emb

        if embeddings is not None:
            return embeddings

        raise ValueError(
            f"No supported modality found in dataset features: {list(features.keys())}"
        )


class LanguageBindImageWrapper(_LanguageBindBase):
    """MTEB wrapper for LanguageBind image + text."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        revision: str | None = None,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        _apply_languagebind_compat()
        from languagebind import (
            LanguageBindImage,
            LanguageBindImageProcessor,
            LanguageBindImageTokenizer,
        )

        self.model_name = model_name
        self.device = device

        self.model = LanguageBindImage.from_pretrained(
            model_name, revision=revision
        ).to(self.device)
        self.model.eval()
        self.tokenizer = LanguageBindImageTokenizer.from_pretrained(
            model_name, revision=revision
        )
        self.processor = LanguageBindImageProcessor(self.model.config, self.tokenizer)

    def get_image_embeddings(
        self,
        inputs: DataLoader[ImageInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        """Get image-only embeddings."""
        import torch

        with torch.inference_mode():
            all_embeddings = []

            for batch in tqdm(
                inputs,
                disable=not show_progress_bar,
                desc="Processing image batches",
            ):
                images = list(batch["image"])
                processed = torch.stack(
                    [self.processor.transform(img) for img in images]
                ).to(self.device)

                with torch.autocast(
                    torch.device(self.device).type, dtype=torch.bfloat16
                ):
                    vision_outputs = self.model.vision_model(pixel_values=processed)
                    image_embeds = self.model.visual_projection(vision_outputs[1])
                    image_embeds /= image_embeds.norm(dim=-1, keepdim=True)
                    all_embeddings.append(image_embeds.cpu().float().numpy())

            return np.vstack(all_embeddings)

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
        has_text = "text" in features
        has_image = "image" in features

        embeddings = None
        if has_text:
            text_emb = self.get_text_embeddings(
                inputs, prompt_type=prompt_type, **kwargs
            )
            embeddings = text_emb if embeddings is None else embeddings + text_emb
        if has_image:
            image_emb = self.get_image_embeddings(inputs, **kwargs)
            embeddings = image_emb if embeddings is None else embeddings + image_emb

        if embeddings is not None:
            return embeddings

        raise ValueError(
            f"No supported modality found in dataset features: {list(features.keys())}"
        )


class LanguageBindOmniWrapper(AbsEncoder):
    """MTEB wrapper composing the LanguageBind video, audio, and image models.

    Wraps :class:`LanguageBindVideoWrapper`, :class:`LanguageBindAudioWrapper`,
    and :class:`LanguageBindImageWrapper`, dispatching each input to the
    sub-model for its modality. Text is encoded with the audio model's own text
    tower when audio is the task's only other modality, and with the tower
    shared by video and image otherwise. For inputs spanning multiple modalities
    the per-modality embeddings are summed, producing a single embedding for
    text / image / audio / video.
    """

    def __init__(
        self,
        *args: Any,
        device: str | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        num_frames: int | None = 8,
        max_samples: int | None = None,
        **kwargs: Any,
    ):
        # The composite model has no checkpoint of its own; the model name that
        # ModelMeta passes positionally is unused and absorbed by *args.

        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.video_model = LanguageBindVideoWrapper(
            language_bind_video_ft.name,
            revision=language_bind_video_ft.revision,
            device=device,
            fps=fps,
            max_frames=max_frames,
            num_frames=num_frames,
            max_samples=max_samples,
        )
        self.audio_model = LanguageBindAudioWrapper(
            language_bind_audio_ft.name,
            revision=language_bind_audio_ft.revision,
            device=device,
        )
        self.image_model = LanguageBindImageWrapper(
            language_bind_image.name,
            revision=language_bind_image.revision,
            device=device,
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        features = inputs.dataset.features
        has_text = "text" in features
        has_audio = "audio" in features
        has_video = "video" in features
        has_image = "image" in features

        embeddings = None
        if has_text:
            modalities = set(task_metadata.modalities)
            text_model = (
                self.audio_model
                if "audio" in modalities and not modalities & {"video", "image"}
                else self.video_model
            )
            text_emb = text_model.get_text_embeddings(
                inputs, prompt_type=prompt_type, **kwargs
            )
            embeddings = text_emb if embeddings is None else embeddings + text_emb
        if has_image:
            image_emb = self.image_model.get_image_embeddings(inputs, **kwargs)
            embeddings = image_emb if embeddings is None else embeddings + image_emb
        if has_audio:
            audio_emb = self.audio_model.get_audio_embeddings(inputs, **kwargs)
            embeddings = audio_emb if embeddings is None else embeddings + audio_emb
        if has_video:
            video_emb = self.video_model.get_video_embeddings(inputs, **kwargs)
            embeddings = video_emb if embeddings is None else embeddings + video_emb

        if embeddings is not None:
            return embeddings

        raise ValueError(
            f"No supported modality found in dataset features: {list(features.keys())}"
        )


_LANGUAGE_BIND_CITATION = r"""
@inproceedings{binzhu_languagebind_2024,
  archiveprefix = {arXiv},
  author = {Bin Zhu and Bin Lin and Munan Ning and Yang Yan and Jiaxi Cui and WANG HongFa and Yatian Pang and Wenhao Jiang and Junwu Zhang and Zongwei Li and Cai Wan Zhang and Zhifeng Li and Wei Liu and Li Yuan},
  booktitle = {The Twelfth International Conference on Learning Representations},
  eprint = {2310.01852},
  title = {LanguageBind: Extending Video-Language Pretraining to N-modality by Language-based Semantic Alignment},
  url = {https://openreview.net/forum?id=QmZKc7UZCy},
  year = {2024},
}
"""

_LANGUAGE_BIND_COMMON = dict(
    languages=["eng-Latn"],
    release_date="2023-10-03",
    open_weights=True,
    public_training_code="https://github.com/PKU-YuanGroup/LanguageBind",
    public_training_data=None,
    framework=["PyTorch"],
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(),
    citation=_LANGUAGE_BIND_CITATION,
    license="mit",
    reference="https://github.com/PKU-YuanGroup/LanguageBind",
    # transformers<4.46 needs tokenizers 0.19, which cannot build for Python 3.15
    extra_requirements_groups=[
        "languagebind[video,audio]==0.1.0; python_version < '3.15'",
        "datasets>=3.3.0,<5.0.0",
        "librosa>=0.10.0",
        "torchcodec>=0.1.0; sys_platform == 'linux'",
        "transformers>=4.40.0,<4.46; python_version < '3.15'",
    ],
    max_tokens=77,
    embed_dim=768,
)


language_bind_video_ft = ModelMeta(
    loader=LanguageBindVideoWrapper,
    name="LanguageBind/LanguageBind_Video_FT",
    revision="13f52c20ce666a7d017bcd00522039f4ab034a66",
    n_parameters=427_616_513,
    n_embedding_parameters=37_945_344,
    memory_usage_mb=1631,
    modalities=["video", "text"],
    loader_kwargs=dict(num_frames=8),
    **_LANGUAGE_BIND_COMMON,
)

language_bind_audio_ft = ModelMeta(
    loader=LanguageBindAudioWrapper,
    name="LanguageBind/LanguageBind_Audio_FT",
    revision="4820c496563c46acfb1ff9a486fae5319f16257e",
    n_parameters=345_000_000,
    n_embedding_parameters=37_945_344,
    memory_usage_mb=1316,
    modalities=["audio", "text"],
    loader_kwargs=dict(),
    **_LANGUAGE_BIND_COMMON,
)

language_bind_image = ModelMeta(
    loader=LanguageBindImageWrapper,
    name="LanguageBind/LanguageBind_Image",
    revision="d8c2e37b439f4fc47c649dc8b90cdcd3a4e0c80e",
    n_parameters=427_616_513,
    n_embedding_parameters=37_945_344,
    memory_usage_mb=1631,
    modalities=["image", "text"],
    loader_kwargs=dict(),
    **_LANGUAGE_BIND_COMMON,
)

language_bind_omni = ModelMeta(
    loader=LanguageBindOmniWrapper,
    name="LanguageBind/LanguageBind_Omni",
    revision="d8c2e37b439f4fc47c649dc8b90cdcd3a4e0c80e",
    n_parameters=427_616_513 + 345_000_000 + 427_616_513,
    n_embedding_parameters=37_945_344,
    memory_usage_mb=1631 + 1316 + 1631,
    modalities=["image", "text", "audio", "video"],
    loader_kwargs=dict(num_frames=8),
    **_LANGUAGE_BIND_COMMON,
)
