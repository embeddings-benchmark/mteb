"""VidVec (https://github.com/iyttor/VidVec): VideoLLaMA3-7B turned into a video-text embedder.

The checkpoint ships its own inference code (``modeling_vidvec.py``), which this wrapper reuses for pooling: a video
or caption is wrapped in a "Summarize above ... in one word: " prompt followed by an ``<emb>`` assistant turn, and
the embedding is the L2-normalised last-layer hidden state at the position before ``<emb>`` (located after
VideoLLaMA3's visual token compression). Videos are sampled at 2 fps with at most 180 frames, the settings of every
number in the paper (``vidvec_prompts.py`` in the checkpoint).

The paper's retrieval scores rescale the similarity matrix with dual-softmax inference over the whole test set
(``vidvec/retrieval.py`` in the GitHub repository); mteb scores plain cosine similarity, so it reports lower numbers.
The paper's two-stage "VidVec" text-to-video numbers also rerank the top 5 with the MLLM head, which is not part of
the embedding model.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import FramesCollator, single_clip_dataloader
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType, VideoMetadata

# Prompts and decode settings of the evaluation protocol, from vidvec_prompts.py in the checkpoint:
# https://huggingface.co/iyttor/VidVec-7B/blob/21e271e89be36b0ea0098cb5f5c2630977512d49/vidvec_prompts.py
VIDVEC_VIDEO_PROMPT = "Summarize above video in one word: "
VIDVEC_TEXT_PROMPT = "Summarize above sentence in one word: "
VIDVEC_EMB_TOKEN = "<emb>"  # noqa: S105
VIDVEC_FPS = 2
VIDVEC_MAX_FRAMES = 180


def _ffmpeg_fps_indices(
    num_frames: int, source_fps: float, fps: float, max_frames: int
) -> list[int]:
    """Frames VideoLLaMA3's processor keeps: ffmpeg's ``fps`` filter, then a uniform cap of ``max_frames``.

    The processor decodes with ``ffmpeg -vf fps=<fps>:round=down`` (``processing_videollama3.py``), which keeps the
    last source frame of every ``1/fps`` second slot and emits only the slots that end by the end of the stream;
    above ``max_frames`` it keeps ``np.linspace(0, n - 1, max_frames, dtype=int)`` of them. Checked against
    ffmpeg's output frame for frame on MSR-VTT, MSVD and DiDeMo clips.
    """
    import numpy as np

    step = source_fps / fps
    n_slots = max(1, int(num_frames / step + 1e-6))
    indices = [
        min(num_frames - 1, math.ceil((k + 1) * step) - 1) for k in range(n_slots)
    ]
    if len(indices) > max_frames:
        indices = [
            indices[j] for j in np.linspace(0, len(indices) - 1, max_frames, dtype=int)
        ]
    return indices


class _VidVecFramesCollator(FramesCollator):
    """Samples frames as the checkpoint's own video loader does (see ``_ffmpeg_fps_indices``)."""

    def __init__(self, *, fps: float, max_frames: int) -> None:
        super().__init__(fps=fps, max_frames=max_frames, min_frames=1)

    def __call__(self, inputs: list[dict[str, Any]]) -> BatchedInput:
        for row in inputs:
            video = row["video"]
            meta = video.metadata
            source_fps = meta.average_fps
            if not source_fps or not meta.num_frames:
                # no frame rate to sample by: fall back to mteb's sampler
                row["video"], row["video_metadata"] = self.resample_video(
                    video, fps=self.fps, max_frames=self.max_frames, min_frames=1
                )
                continue
            # container frame counts can include trailing frames that do not decode, which ffmpeg skips too;
            # drop them one at a time, as FramesCollator.resample_video does
            n = meta.num_frames
            while True:
                indices = _ffmpeg_fps_indices(n, source_fps, self.fps, self.max_frames)
                try:
                    frames = video.get_frames_at(indices).data
                    break
                except RuntimeError as e:
                    undecodable = any(
                        msg in str(e)
                        for msg in ("no more frames", "Invalid data found")
                    )
                    if not undecodable or n <= 1:
                        raise
                    n -= 1
            row["video"] = frames
            row["video_metadata"] = {
                "fps": source_fps,
                "total_num_frames": n,
                "duration": meta.end_stream_seconds,
                "frames_indices": indices,
            }
        return cast(
            "BatchedInput", {key: [row[key] for row in inputs] for key in inputs[0]}
        )


def _emb_turn() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": f"{VIDVEC_EMB_TOKEN}."}],
    }


class VidVecWrapper(AbsEncoder):
    """Wrapper for VidVec video-text embedding models (VideoLLaMA3 remote code)."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | int | torch.device | None = None,
        fps: float = VIDVEC_FPS,
        max_frames: int = VIDVEC_MAX_FRAMES,
        video_prompt: str = VIDVEC_VIDEO_PROMPT,
        text_prompt: str = VIDVEC_TEXT_PROMPT,
        model_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoModel

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.fps = fps
        self.max_frames = max_frames
        self.video_prompt = video_prompt
        self.text_prompt = text_prompt
        # The checkpoint's AutoModel (VidVecModel) loads in bf16, picks flash-attention-2 when it is installed,
        # and attaches the VideoLLaMA3 processor at the same revision.
        self.model = AutoModel.from_pretrained(
            model_name,
            revision=revision,
            trust_remote_code=True,
            **(model_kwargs or {}),
        ).to(self.device)
        self.model.eval()
        self.processor = self.model.processor
        self.emb_token_id = self.model.emb_token_id
        self.pad_token_id = self.processor.tokenizer.pad_token_id

    def _video_conversation(
        self,
        frames: torch.Tensor,
        metadata: VideoMetadata,
        text: str | None,
    ) -> list[dict[str, Any]]:
        """VidVec's video message (``build_video_message``) with frames already sampled by the collator.

        The processor only decodes a video when it is given a path; given frames, it uses them as they are, and
        the chat template writes each frame's timestamp, as it does for frames it decodes itself.
        """
        source_fps = metadata["fps"] or float(self.fps)
        frame_list = [frame.numpy() for frame in frames]
        # the processor's timestamp of a frame is the start of its 1/fps slot
        timestamps = [
            math.floor(i * self.fps / source_fps) / self.fps
            for i in metadata["frames_indices"]
        ]
        video = {
            "type": "video",
            "video": frame_list,
            "num_frames": len(frame_list),
            "timestamps": timestamps,
        }
        content: list[dict[str, Any]] = []
        if text:
            # text that comes with the video goes before it, in the checkpoint's pre-prompt slot
            content.append({"type": "text", "text": text})
        content += [video, {"type": "text", "text": self.video_prompt}]
        return [{"role": "user", "content": content}, _emb_turn()]

    def _text_conversation(self, text: str) -> list[dict[str, Any]]:
        """VidVec's caption message (``build_text_message``)."""
        return [
            {
                "role": "user",
                "content": [{"type": "text", "text": f"{text}\n{self.text_prompt}"}],
            },
            _emb_turn(),
        ]

    def _embed_video(self, conversation: list[dict[str, Any]]) -> torch.Tensor:
        # the checkpoint's own pooling; VideoLLaMA3's token compression needs one clip per forward pass
        return self.model._embed(conversation, fps=self.fps, max_frames=self.max_frames)

    def _embed_texts(self, texts: list[str]) -> torch.Tensor:
        """Embed a batch of captions, right-padded so each caption's <emb> keeps its position."""
        import torch
        import torch.nn.functional as F

        ids = [
            self.processor(
                conversation=self._text_conversation(text),
                padding=True,
                return_tensors="pt",
            )["input_ids"][0]
            for text in texts
        ]
        length = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(ids), length), dtype=torch.long)
        for row, x in enumerate(ids):
            input_ids[row, : len(x)] = x
            attention_mask[row, : len(x)] = 1
        is_emb = input_ids == self.emb_token_id
        if not bool(is_emb.any(dim=1).all()):
            raise RuntimeError(f"{VIDVEC_EMB_TOKEN} not found in the model input")
        positions = torch.argmax(is_emb.int(), dim=1) - 1
        out = self.model(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
            output_hidden_states=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        hidden = out.hidden_states[-1]
        features = hidden[
            torch.arange(len(ids), device=hidden.device), positions.to(hidden.device)
        ]
        return F.normalize(features.float(), dim=-1).cpu()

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

        features = inputs.dataset.features  # type: ignore[attr-defined]
        has_video = "video" in features
        has_text = "text" in features
        if not has_video and not has_text:
            raise ValueError(
                f"VidVec encodes text and video, got features {list(features)}"
            )
        show_progress_bar = kwargs.get("show_progress_bar", True)

        all_embeddings: list[torch.Tensor] = []
        with torch.inference_mode():
            if has_video:
                inputs.collate_fn = _VidVecFramesCollator(
                    fps=self.fps, max_frames=self.max_frames
                )
                inputs = single_clip_dataloader(
                    inputs,
                    "VideoLLaMA3 compresses visual tokens for one clip at a time",
                )
                for batch in tqdm(
                    inputs, disable=not show_progress_bar, desc="Encoding videos"
                ):
                    texts = batch.get("text") or [None] * len(batch["video"])
                    for frames, metadata, text in zip(
                        batch["video"], batch["video_metadata"], texts, strict=True
                    ):
                        conversation = self._video_conversation(frames, metadata, text)
                        all_embeddings.append(self._embed_video(conversation)[None])
            else:
                for batch in tqdm(
                    inputs, disable=not show_progress_bar, desc="Encoding texts"
                ):
                    all_embeddings.append(self._embed_texts(batch["text"]))
        return torch.cat(all_embeddings, dim=0).numpy()


VIDVEC_CITATION = r"""
@inproceedings{tzachor_vidvec_2026,
  author = {Tzachor, Issar and Samuel, Dvir and Ben-Ari, Rami},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  title = {VidVec: Unlocking Video MLLM Embeddings for Video-Text Retrieval},
  year = {2026},
}
"""

vidvec_7b = ModelMeta(
    loader=VidVecWrapper,
    name="iyttor/VidVec-7B",
    revision="21e271e89be36b0ea0098cb5f5c2630977512d49",
    release_date="2026-11-05",
    languages=["eng-Latn"],
    n_parameters=8_044_744_944,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=15344,
    max_tokens=32768,
    embed_dim=3584,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/iyttor/VidVec",
    public_training_data="https://huggingface.co/datasets/WenhaoWang/VideoUFO",
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/iyttor/VidVec-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    # LoRA trained on VideoUFO caption pairs only (text, no videos)
    training_datasets=set(),
    adapted_from="DAMO-NLP-SG/VideoLLaMA3-7B",
    modalities=["video", "text"],
    model_type=["dense"],
    citation=VIDVEC_CITATION,
    # the remote code needs transformers==4.46.3 plus decord and ffmpeg-python (and the ffmpeg binary), which
    # mteb does not ship; see https://huggingface.co/iyttor/VidVec-7B#requirements. Install flash-attn as well:
    # without it the vision encoder attends over all frames of a clip with a dense mask, which needs over 24 GB.
    extra_requirements_groups=["video", "transformers-v4"],
)
