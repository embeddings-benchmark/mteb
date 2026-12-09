from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import VideoCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)

WAVE_MODEL = "tsinghua-ee/WAVE-7B"
WAVE_REVISION = "7d51cdaecfaabb9c529a447249cd4c2a6df8ce5b"


def load_wave_backbone(
    model_name_or_path: str,
    revision: str,
    torch_dtype: torch.dtype | str,
    **kwargs: Any,
) -> Any:  # noqa: ANN401 -- class resolved dynamically from the repo's auto_map
    """Load the WAVE-7B thinker through the repo's ``trust_remote_code`` model.

    The repo is self-contained: the BEATs weights, the ``classify_linear`` fusion
    head and the ``beats_ln`` / ``beats_proj`` audio adaptors all ship inside its
    shards, and its ``config.json`` sets ``classify_type="all_layer"``.
    """
    import torch
    from transformers import AutoModel

    # The BEATs branch runs under a hardcoded ``torch.amp.autocast("cuda", ...)``
    # block in the remote code, so it cannot run on CPU.
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{model_name_or_path} requires a CUDA device: the WAVE-7B backbone runs "
            "its BEATs audio encoder under a hardcoded CUDA autocast block."
        )
    if torch_dtype in {torch.bfloat16, "bfloat16"} and not (
        torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            f"{model_name_or_path} runs in bfloat16 by default, which this GPU lacks."
        )
    return AutoModel.from_pretrained(
        model_name_or_path,
        revision=revision,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        **kwargs,
    )


def load_wave_processor(model_name_or_path: str, revision: str) -> Any:  # noqa: ANN401 -- class resolved dynamically from the repo's auto_map
    """Load WAVE-7B's multimodal processor.

    The repo ships no ``processor_config.json``, so
    ``AutoProcessor.from_pretrained`` silently returns the bare
    ``Qwen2TokenizerFast`` instead of honouring the ``AutoProcessor`` entry in
    ``config.json``'s ``auto_map``. Resolve that entry explicitly, and only
    fall back to ``AutoProcessor`` if the repo ever gains a processor config.
    """
    from transformers import AutoConfig, AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = AutoConfig.from_pretrained(
        model_name_or_path, revision=revision, trust_remote_code=True
    )
    reference = (getattr(config, "auto_map", None) or {}).get("AutoProcessor")
    if reference is not None:
        processor_cls = get_class_from_dynamic_module(
            reference, model_name_or_path, revision=revision
        )
        return processor_cls.from_pretrained(
            model_name_or_path, revision=revision, trust_remote_code=True
        )

    processor = AutoProcessor.from_pretrained(
        model_name_or_path, revision=revision, trust_remote_code=True
    )
    if not hasattr(processor, "replace_multimodal_special_tokens"):
        raise TypeError(
            f"Expected a Qwen2.5-Omni style processor for "
            f"{model_name_or_path}, got {type(processor).__name__}."
        )
    return processor


class WaveWrapper(AbsEncoder):
    """MTEB wrapper for WAVE-7B (Qwen2.5-Omni thinker + BEATs + all-layer fusion).

    Follows the official evaluation pipeline in https://github.com/TCL606/WAVE
    (``qwenvl/data/data_qwen.py`` and the ``pred_embeds`` branch of
    ``Qwen2_5OmniThinkerForConditionalGeneration.forward``):

    * Media inputs (audio, silent video, video with audio, optionally with a
      text instruction) go through the user turn of the chat template. The
      embedding is the last-token hidden state of all 28 decoder layers,
      concatenated and projected by ``classify_linear``. Without a text
      instruction the prompt is "Please describe the video." or "Please
      describe the audio.", as in the paper's retrieval protocol.
    * Text-only inputs are the retrieval "label" side: the raw text followed
      by ``<|im_end|>``, no chat template, embedded as the final-layer hidden
      state of the last token (no ``classify_linear``).
    * Video is sampled at 2 fps (``base_interval=0.5``), at most 128 frames,
      with 784 to 176400 pixels per frame. Audio keeps its full length (16
      kHz, 300 s chunks, padded to at least 1 s) and feeds both the Whisper
      encoder and BEATs; when a video has audio, it is interleaved with the
      frames (``use_audio_in_video``).

    Embeddings are L2-normalised here; the model does not normalise internally.
    """

    AUDIO_SAMPLING_RATE = 16_000
    # data_qwen.process_audio splits audio into 300 s chunks, each padded to 1 s.
    AUDIO_CHUNK_SEC = 300
    MIN_AUDIO_SEC = 1
    POSITION_ID_PER_SECONDS = 25
    EMBED_DIM = 3584
    VIDEO_PROMPT = "Please describe the video."
    AUDIO_PROMPT = "Please describe the audio."
    # Text-only inputs use the official label path (raw text, final layer).
    TEXT_ONLY_LABEL_PATH = True

    def __init__(
        self,
        model_name: str,
        revision: str,
        *,
        device: str | None = None,
        torch_dtype: torch.dtype | str = "bfloat16",
        # scripts/test.sh and the paper: 2 fps (interval 0.5 s), at most 128 frames
        fps: float = 2.0,
        max_frames: int = 128,
        # scripts/test.sh: MIN_PIXELS=784, MAX_PIXELS=176400
        min_pixels: int = 784,
        max_pixels: int = 176_400,
        video_batch_size: int = 1,
        **kwargs: Any,
    ) -> None:
        model = load_wave_backbone(model_name, revision, torch_dtype, **kwargs)
        self._setup(
            model,
            processor_name_or_path=model_name,
            processor_revision=revision,
            device=device,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            collator=VideoCollator(
                target_sampling_rate=self.AUDIO_SAMPLING_RATE,
                fps=fps,
                max_frames=max_frames,
            ),
            video_batch_size=video_batch_size,
        )

    def _setup(
        self,
        model: Any,  # noqa: ANN401 -- remote-code (or PEFT-wrapped) model
        *,
        processor_name_or_path: str,
        processor_revision: str,
        device: str | None,
        min_pixels: int,
        max_pixels: int,
        collator: VideoCollator,
        video_batch_size: int,
    ) -> None:
        self.device = device or "cuda"
        self.model = model.to(self.device).eval()

        self.processor = load_wave_processor(processor_name_or_path, processor_revision)
        self.tokenizer = self.processor.tokenizer

        image_processor = self.processor.image_processor
        image_processor.max_pixels = max_pixels
        image_processor.min_pixels = min_pixels
        if getattr(image_processor, "size", None) is not None:
            image_processor.size["longest_edge"] = max_pixels
            image_processor.size["shortest_edge"] = min_pixels

        self.video_batch_size = video_batch_size
        self.collator = collator

    @staticmethod
    def _frames_to_thwc(frames: torch.Tensor) -> np.ndarray:
        """Convert torchcodec ``(T, C, H, W)`` uint8 frames to ``(T, H, W, C)``."""
        return frames.permute(0, 2, 3, 1).contiguous().numpy()

    def _build_prompt(
        self, caption: str | None, has_video: bool, has_audio: bool
    ) -> str:
        """Build the bare user-turn prompt for a modality combination.

        Mirrors ``process_omni_conversations`` in ``data_qwen.py``: a single
        media tag (video takes precedence, with audio folded in via
        ``use_audio_in_video``), then the text part, with the chat template
        stripped down to the user content.
        """
        content: list[dict[str, Any]] = []
        if has_video:
            content.append({"type": "video"})
        elif has_audio:
            content.append({"type": "audio"})

        if caption is None:
            caption = self.VIDEO_PROMPT if has_video else self.AUDIO_PROMPT
        content.append({"type": "text", "text": caption})

        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=False,
            tokenize=False,
        )
        return text[0].split("<|im_start|>user\n")[-1].strip()

    @staticmethod
    def _load_waveform(audio: Any) -> np.ndarray:  # noqa: ANN401 -- AudioInputItem or dict
        """Return the waveform to embed; WAVE keeps the full clip."""
        return np.asarray(audio["array"], dtype=np.float32)

    def _prepare_audio(
        self, audios: list[Any]
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor], list[int]]:
        """Build Whisper features, raw BEATs waveforms and placeholder counts.

        Mirrors ``data_qwen.process_audio``: each clip is cut into 300 s
        chunks, each chunk padded to at least 1 s and featurised on its own;
        the clip's placeholder count is the sum over its chunks. The raw
        waveform (padded to at least 1 s) goes to BEATs, which chunks it the
        same way inside the model.
        """
        import torch

        if not audios:
            return {}, [], []

        sr = self.AUDIO_SAMPLING_RATE
        chunk = self.AUDIO_CHUNK_SEC * sr
        min_len = self.MIN_AUDIO_SEC * sr
        features, masks, raw_wavs, audio_lengths = [], [], [], []
        for audio in audios:
            waveform = self._load_waveform(audio)
            length = 0
            for start in range(0, max(len(waveform), 1), chunk):
                segment = waveform[start : start + chunk]
                if segment.shape[0] < min_len:
                    segment = np.pad(segment, (0, min_len - segment.shape[0]))
                out = self.processor.feature_extractor(
                    segment,
                    sampling_rate=sr,
                    padding="max_length",
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                mask = out.pop("attention_mask")
                features.append(out.pop("input_features"))
                masks.append(mask)
                # Mirrors Qwen2_5OmniProcessor.__call__: conv then pooling.
                input_lengths = (mask.sum(-1) - 1) // 2 + 1
                length += int(((input_lengths - 2) // 2 + 1).sum())
            audio_lengths.append(length)
            if waveform.shape[0] < min_len:
                waveform = np.pad(waveform, (0, min_len - waveform.shape[0]))
            raw_wavs.append(torch.from_numpy(np.ascontiguousarray(waveform)))

        audio_inputs = {
            "input_features": torch.cat(features, dim=0),
            "feature_attention_mask": torch.cat(masks, dim=0),
        }
        return audio_inputs, raw_wavs, audio_lengths

    def _prepare_video(
        self, videos: list[Any], durations: list[float | None]
    ) -> tuple[dict[str, Any], list[float]]:
        """Build video pixel inputs and the per-grid second offsets."""
        import torch

        if not videos:
            return {}, []

        frames = [self._frames_to_thwc(v) for v in videos]
        processed = dict(
            self.processor.image_processor(
                images=None, videos=frames, return_tensors="pt"
            )
        )
        temporal_patch_size = self.processor.image_processor.temporal_patch_size
        second_per_grid = []
        for i, frame_stack in enumerate(frames):
            duration = durations[i] if i < len(durations) else None
            # fps = sampled frames / clip duration, as in data_qwen.video_decord
            fps = (len(frame_stack) / duration) if duration else 1.0
            second_per_grid.append(temporal_patch_size / fps)
        # Must be a tensor: the backbone does ``2.0 * second_per_grids`` and
        # indexes it per video, both of which fail on a plain list. The stock
        # processor only gets a tensor via ``BatchFeature(tensor_type="pt")``.
        processed["video_second_per_grid"] = torch.tensor(
            second_per_grid, dtype=torch.float32
        )
        return processed, second_per_grid

    def _tokenize(
        self,
        prompts: list[str],
        *,
        audio_lengths: list[int],
        video_grid_thw: torch.Tensor,
        second_per_grid: list[float],
        use_audio_in_video: bool,
        seconds_per_chunk: float | None,
    ) -> dict[str, torch.Tensor]:
        """Expand media placeholders and tokenize with left padding."""
        prompts = self.processor.replace_multimodal_special_tokens(
            prompts,
            iter(audio_lengths),
            iter([]),  # no image inputs
            iter(video_grid_thw),
            video_second_per_grid=iter(second_per_grid),
            use_audio_in_video=use_audio_in_video,
            position_id_per_seconds=self.POSITION_ID_PER_SECONDS,
            seconds_per_chunk=seconds_per_chunk,
        )
        if audio_lengths:
            # BEATs features are interleaved 1:1 with the Whisper features, so
            # every audio placeholder is doubled (data_qwen.py, use_beats path).
            prompts = [p.replace("<|AUDIO|>", "<|AUDIO|><|AUDIO|>") for p in prompts]

        # Left padding is required: pooling reads the last token of each row.
        return self.tokenizer(
            prompts, padding=True, padding_side="left", return_tensors="pt"
        )

    def _unpack(self, batch: BatchedInput) -> tuple[list, list, list, list]:
        """Split a batch into text / video / audio / duration columns, validating it."""
        name = type(self).__name__
        texts = batch.get("text") or []
        videos = batch.get("video") or []
        audios = batch.get("audio") or []
        if not (texts or videos or audios):
            if not batch:
                raise ValueError(f"{name} received an empty batch.")
            raise ValueError(
                f"{name} supports at least one of text, video or audio, but the "
                f"batch only carries {sorted(batch)}. There is no image-only path."
            )
        return texts, videos, audios, batch.get("video_duration") or []

    def _encode_text_only(self, texts: list[str]) -> torch.Tensor:
        """Embed captions the way WAVE embeds retrieval labels.

        ``label_ids`` branch of the official forward: ``caption<|im_end|>``
        tokenized without a chat template, run through the decoder, and the
        final-layer (post-norm) hidden state of the last token is the
        embedding. Position ids are counted from the first real token so a
        left-padded row matches the unpadded single-sample run.
        """
        tokenized = self.tokenizer(
            [t + "<|im_end|>" for t in texts],
            padding=True,
            padding_side="left",
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state[:, -1, :]

    def _encode_batch(self, batch: BatchedInput) -> torch.Tensor:
        import torch

        texts, videos, audios, durations = self._unpack(batch)
        if self.TEXT_ONLY_LABEL_PATH and not (videos or audios):
            embeds = self._encode_text_only(texts)
            return torch.nn.functional.normalize(embeds.float(), p=2, dim=-1)

        # data_qwen.py folds audio into the video stream when both are present.
        use_audio_in_video = bool(videos) and bool(audios)

        audio_inputs, raw_wavs, audio_lengths = self._prepare_audio(audios)
        video_inputs, second_per_grid = self._prepare_video(videos, durations)

        prompts = [
            self._build_prompt(
                texts[i] if i < len(texts) else None, bool(videos), bool(audios)
            )
            for i in range(max(len(texts), len(videos), len(audios)))
        ]
        tokenized = self._tokenize(
            prompts,
            audio_lengths=audio_lengths,
            video_grid_thw=video_inputs.get("video_grid_thw", []),
            second_per_grid=second_per_grid,
            use_audio_in_video=use_audio_in_video,
            # data_qwen.py: seconds_per_chunk = 2.0 * second_per_grid_ts[0]
            seconds_per_chunk=2.0 * second_per_grid[0] if second_per_grid else None,
        )

        model_inputs = self._to_device({**tokenized, **audio_inputs, **video_inputs})
        if audios:
            model_inputs["input_raw_wav"] = [w.to(self.device) for w in raw_wavs]
            model_inputs["use_audio_in_video"] = use_audio_in_video

        embeds = self.model(**model_inputs, pred_embeds=True, return_dict=True)
        return torch.nn.functional.normalize(embeds.mllm_embeds.float(), p=2, dim=-1)

    def _to_device(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Move every tensor in ``inputs`` to the model's device, leaving the rest."""
        import torch

        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }

    def _collate(self, inputs: list[dict[str, Any]]) -> BatchedInput:
        for row in inputs:
            if "video" in row:
                row["video_duration"] = row["video"].metadata.end_stream_seconds
        return self.collator(inputs)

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
        import torch
        from torch.utils.data import DataLoader

        with torch.inference_mode():
            features = inputs.dataset.features
            if "video" in features:
                inputs = DataLoader(
                    inputs.dataset,
                    batch_size=self.video_batch_size,
                    collate_fn=self._collate,
                    num_workers=inputs.num_workers,
                    shuffle=False,
                )
            elif "audio" in features:
                inputs.collate_fn = self._collate

            all_embeddings: list[torch.Tensor] = []
            for batch in tqdm(inputs, desc="Encoding"):
                all_embeddings.append(self._encode_batch(batch).cpu())
            return torch.cat(all_embeddings, dim=0).float()


_WAVE_CITATION = r"""
@inproceedings{tang_wave_2026,
  author = {Tang, Changli and Xiao, Qinfan and Mei, Ke and Wang, Tianyi and Rao, Fengyun and Zhang, Chao},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  title = {{WAVE}: Learning Unified \& Versatile Audio-Visual Embeddings with Multimodal {LLM}},
  url = {https://openreview.net/forum?id=MiV3WXDYJb},
  year = {2026},
}
"""

# Table 1 of the paper: stage 2 trains on MSVD, DiDeMo, ActivityNet Captions,
# MSR-VTT, VATEX, YouCook2, Shot2Story, Panda-70M (video-text), AudioSet and
# VGGSound (video-audio), AudioCaps, AudioSet-SL and Clotho (audio-text); stage 1
# adds WavCaps, AudioCaps and Clotho. Splits are not stated.
_WAVE_TRAINING_DATASETS = {
    "ActivityNetCaptionsT2VRetrieval",
    "ActivityNetCaptionsV2TRetrieval",
    "AudioCapsA2TRetrieval",
    "AudioCapsT2ARetrieval",
    "AudioCapsAVA2VRetrieval",
    "AudioCapsAVAT2VRetrieval",
    "AudioCapsAVT2VARetrieval",
    "AudioCapsAVT2VRetrieval",
    "AudioCapsAVV2ARetrieval",
    "AudioCapsAVV2TRetrieval",
    "AudioCapsAVVA2TRetrieval",
    "AudioCapsAVVT2ARetrieval",
    "AudioSet",
    "AudioSetMini",
    "AudioSetStrongA2TRetrieval",
    "AudioSetStrongT2ARetrieval",
    "ClothoA2TRetrieval",
    "ClothoT2ARetrieval",
    "DiDeMoA2VRetrieval",
    "DiDeMoAT2VRetrieval",
    "DiDeMoT2VARetrieval",
    "DiDeMoT2VRetrieval",
    "DiDeMoV2ARetrieval",
    "DiDeMoV2TRetrieval",
    "DiDeMoVA2TRetrieval",
    "DiDeMoVT2ARetrieval",
    "MSRVTTA2V",
    "MSRVTTAT2V",
    "MSRVTTT2V",
    "MSRVTTT2VA",
    "MSRVTTV2A",
    "MSRVTTV2T",
    "MSRVTTVA2T",
    "MSRVTTVT2A",
    "MSVDT2VRetrieval",
    "MSVDV2TRetrieval",
    "Panda70MT2VARetrieval",
    "Panda70MT2VRetrieval",
    "Panda70MV2TRetrieval",
    "Panda70MVA2TRetrieval",
    "Shot2Story20KA2VRetrieval",
    "Shot2Story20KAT2VRetrieval",
    "Shot2Story20KT2VARetrieval",
    "Shot2Story20KT2VRetrieval",
    "Shot2Story20KV2ARetrieval",
    "Shot2Story20KV2TRetrieval",
    "Shot2Story20KVA2TRetrieval",
    "Shot2Story20KVT2ARetrieval",
    "VATEXA2VRetrieval",
    "VATEXAT2VRetrieval",
    "VATEXT2VARetrieval",
    "VATEXT2VRetrieval",
    "VATEXV2ARetrieval",
    "VATEXV2TRetrieval",
    "VATEXVA2TRetrieval",
    "VATEXVT2ARetrieval",
    "VGGSoundAVA2VRetrieval",
    "VGGSoundAVAT2VRetrieval",
    "VGGSoundAVT2VARetrieval",
    "VGGSoundAVT2VRetrieval",
    "VGGSoundAVV2ARetrieval",
    "VGGSoundAVV2TRetrieval",
    "VGGSoundAVVA2TRetrieval",
    "VGGSoundAVVT2ARetrieval",
    "VGGSoundV",
    "VGGSoundVA",
    "VGGSoundVideoAudioZeroshot",
    "VGGSoundVideoZeroshot",
    "YouCook2A2VRetrieval",
    "YouCook2AT2VRetrieval",
    "YouCook2T2VARetrieval",
    "YouCook2T2VRetrieval",
    "YouCook2V2ARetrieval",
    "YouCook2V2TRetrieval",
    "YouCook2VA2TRetrieval",
    "YouCook2VT2ARetrieval",
}

wave_7b = ModelMeta(
    loader=WaveWrapper,
    name=WAVE_MODEL,
    revision=WAVE_REVISION,
    release_date="2026-02-11",
    languages=["eng-Latn"],
    n_parameters=9_410_651_007,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=17949,
    max_tokens=32768,
    embed_dim=3584,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/TCL606/WAVE",
    public_training_data=None,
    framework=["PyTorch", "Transformers"],
    reference="https://huggingface.co/tsinghua-ee/WAVE-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_WAVE_TRAINING_DATASETS,
    adapted_from="Qwen/Qwen2.5-Omni-7B",
    superseded_by=None,
    modalities=["text", "audio", "video"],
    model_type=["dense"],
    citation=_WAVE_CITATION,
    # "audio" is appended automatically from `modalities`; "video" (torchcodec)
    # is not. WAVE-7B's remote code needs transformers<4.52, which the
    # "omniretriever" group (same backbone) already pins.
    extra_requirements_groups=["omniretriever", "video"],
)
