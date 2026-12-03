from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import (
    AudioCollator,
    VideoCollator,
    seconds_to_samples,
    single_clip_dataloader,
)
from mteb.models.model_meta import ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader
    from transformers import BatchFeature

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput


# System prompt of candidates, and of queries without a task instruction: the
# `default_system` of the authors' `qwen2_5_omni_emb` template
# https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/discussions/1#6b06b0164bfae2f39a0d1248
DEFAULT_INSTRUCTION = "Represent the user's input."

# Frame sizes of qwen-omni-utils, which the authors' ms-swift template calls on every video
# (VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS)
# https://github.com/QwenLM/Qwen2.5-Omni/blob/main/qwen-omni-utils/src/qwen_omni_utils/v2_5/vision_process.py
# https://github.com/modelscope/ms-swift/blob/main/swift/template/templates/qwen.py
VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
# qwen-omni-utils FPS_MIN_FRAMES
VIDEO_MIN_FRAMES = 4

# Leaves room for the instruction and template in the 32768 positions
# (model_max_length, text_config.max_position_embeddings)
MAX_TEXT_TOKENS = 32_000


class OvisOmniEmbedding(AbsEncoder):
    """Ovis-Omni-Embedding: the Qwen2.5-Omni Thinker with last-token pooling.

    The prompt is the Qwen2.5-Omni chat template with the instruction as the system
    message, an empty assistant turn and `<|endoftext|>`, whose final-layer hidden
    state is the embedding.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        # the checkpoint and its processor are in the `model/` folder of the repository
        subfolder: str = "model",
        # fps=2: qwen-omni-utils FPS=2.0
        fps: float | None = 2.0,
        # 64 is an mteb cap; upstream ships FPS_MAX_FRAMES=768
        max_frames: int | None = 64,
        num_frames: int | None = None,
        # 300 s: chunk_length=300
        # https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B/blob/main/model/preprocessor_config.json
        max_audio_length_seconds: float | None = 300,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        self.model_name = model_name
        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        self.fps = fps
        self.max_frames = max_frames
        self.num_frames = num_frames

        self.processor = Qwen2_5OmniProcessor.from_pretrained(
            model_name, revision=revision, subfolder=subfolder
        )
        # `<|endoftext|>` is also the padding token, so with left padding the last
        # position is the last non-padding token of every row
        self.processor.tokenizer.padding_side = "left"
        self.sampling_rate = self.processor.feature_extractor.sampling_rate
        self.max_samples = seconds_to_samples(
            max_audio_length_seconds, self.sampling_rate
        )

        # The checkpoint is the whole Qwen2.5-Omni model (Thinker, Talker and
        # Token2Wav); only the Thinker is used for embeddings, as in the model card.
        self.model, loading_info = (
            Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_name,
                revision=revision,
                subfolder=subfolder,
                output_loading_info=True,
                **{"torch_dtype": torch.bfloat16, **kwargs},
            )
        )
        if loading_info["missing_keys"]:
            raise RuntimeError(
                f"{len(loading_info['missing_keys'])} Thinker weights were not found in "
                f"{model_name} (e.g. {loading_info['missing_keys'][:3]}); this version "
                "of transformers cannot load the Thinker from the full checkpoint."
            )
        self.model.to(self.device)
        self.model.eval()
        # The embedding is the input of the LM head at the last position, the
        # final-layer hidden state. Taking it there avoids `output_hidden_states`,
        # which keeps every layer of a long video in memory, and the LM head then
        # only scores that position.
        self._last_hidden: torch.Tensor | None = None
        self.model.get_output_embeddings().register_forward_pre_hook(self._keep_last)

    def _keep_last(
        self, _module: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor]:
        self._last_hidden = args[0][:, -1]
        return (args[0][:, -1:, :],)

    @staticmethod
    def _instruction(
        task_metadata: TaskMetadata, prompt_type: PromptType | None
    ) -> str:
        """System prompt: the task's own instruction for queries, else the default.

        The authors pair each query with "the task instruction defined by the
        corresponding benchmark" and encode candidates with the default prompt
        (section 5.1 and figures 8 and 9 of https://arxiv.org/abs/2609.25165).
        Tasks that define no prompt get the default too, not mteb's generic
        per-task-type prompt: that reproduces the MAEB(beta) audio clustering,
        reranking and zero-shot scores of table 2, the generic prompts do not
        (clustering 22.9 against the reported 17.6).
        """
        prompt = task_metadata.prompt
        if isinstance(prompt, dict):
            prompt = prompt.get(prompt_type.value) if prompt_type else None
        if prompt_type == PromptType.document or not prompt:
            return DEFAULT_INSTRUCTION
        return prompt

    def _build_prompts(self, batch: BatchedInput, instruction: str) -> list[str]:
        """Render one prompt per item of the batch."""
        texts = batch.get("text") or []
        images = batch.get("image") or []
        videos = batch.get("video") or []
        audios = batch.get("audio") or []
        batch_size = max(len(texts), len(images), len(videos), len(audios))
        tokenizer = self.processor.tokenizer

        prompts = []
        for i in range(batch_size):
            content: list[dict[str, Any]] = []
            if i < len(images) and images[i] is not None:
                content.append({"type": "image", "image": "placeholder"})
            if i < len(videos) and videos[i] is not None:
                content.append({"type": "video", "video": "placeholder"})
            if i < len(audios) and audios[i] is not None:
                content.append({"type": "audio", "audio": "placeholder"})
            if i < len(texts) and texts[i]:
                text = texts[i]
                ids = tokenizer(text, add_special_tokens=False).input_ids
                if len(ids) > MAX_TEXT_TOKENS:
                    text = tokenizer.decode(ids[:MAX_TEXT_TOKENS])
                # media first, then the text on a new line, as in the authors' data
                # templates (`<image>\nShow three bottles of soft drink.`, figure 8)
                content.append(
                    {"type": "text", "text": f"\n{text}" if content else text}
                )
            messages = [
                {"role": "system", "content": instruction},
                {"role": "user", "content": content},
            ]
            # the embedding template ends with an empty assistant turn and the suffix
            # `<|endoftext|>`, the token that is pooled
            # https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/discussions/1#6b06b0164bfae2f39a0d1248
            prompts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                + "<|endoftext|>"
            )
        return prompts

    def _process(self, batch: BatchedInput, instruction: str) -> BatchFeature:
        """Prompts and media of a batch as model inputs."""
        videos = batch.get("video")
        videos_kwargs: dict[str, Any] = {
            "do_sample_frames": False,
            "use_audio_in_video": False,
            "size": {
                "shortest_edge": VIDEO_MIN_PIXELS,
                "longest_edge": VIDEO_MAX_PIXELS,
            },
        }
        if hasattr(self.processor.video_processor, "cap_pixels_per_frame"):
            # the total pixel budget of qwen-omni-utils (VIDEO_TOTAL_PIXELS)
            videos_kwargs["cap_pixels_per_frame"] = True
        if videos:
            # one video per batch: the rate its frames were sampled at, as
            # qwen-omni-utils computes it (sampled / source frames * source fps);
            # the processor would otherwise assume 2 fps
            timing = batch["video_metadata"][0]
            if timing and timing["fps"]:
                videos_kwargs["fps"] = (
                    len(timing["frames_indices"])
                    / timing["total_num_frames"]
                    * timing["fps"]
                )

        audios = batch.get("audio")
        audio_kwargs: dict[str, Any] = {}
        if audios:
            audios = [
                a["array"] if isinstance(a, dict) and "array" in a else a
                for a in audios
            ]
            # The processor pads every clip to `max_length`, by default the 300 s
            # cap. One second past the longest clip of the batch gives the same
            # features for the real frames (the encoder drops the padding) without
            # computing 300 s of spectrogram per clip.
            longest = max(len(a) for a in audios) + self.sampling_rate
            audio_kwargs["max_length"] = min(longest, self.max_samples or longest)

        return self.processor(
            text=self._build_prompts(batch, instruction),
            images=batch.get("image") or None,
            videos=videos or None,
            audio=audios or None,
            padding=True,
            return_tensors="pt",
            videos_kwargs=videos_kwargs,
            audio_kwargs=audio_kwargs,
        ).to(self.device, dtype=self.model.dtype)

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

        instruction = self._instruction(task_metadata, prompt_type)

        has_video = "video" in inputs.dataset.features
        has_audio = "audio" in inputs.dataset.features
        if has_video:
            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.sampling_rate,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
                max_samples=self.max_samples,
                min_frames=VIDEO_MIN_FRAMES,
            )
            inputs = single_clip_dataloader(
                inputs, "the processor takes one frame rate per call"
            )
        elif has_audio:
            inputs.collate_fn = AudioCollator(
                target_sampling_rate=self.sampling_rate,
                max_samples=self.max_samples,
            )

        all_embeddings: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in tqdm(inputs, desc="Encoding"):
                model_inputs = self._process(batch, instruction)
                self.model(**model_inputs)
                if self._last_hidden is None:
                    raise RuntimeError("The LM head did not run.")
                embeddings = torch.nn.functional.normalize(
                    self._last_hidden.float(), p=2, dim=-1
                )
                self._last_hidden = None
                all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)


ovis_omni_embedding_3b = ModelMeta(
    loader=OvisOmniEmbedding,
    name="ATH-MaaS/Ovis-Omni-Embedding-3B",
    revision="9726d1ad56420a07ba745aafaf5d7030963cda4e",
    release_date="2026-09-23",
    languages=None,
    open_weights=True,
    # the Thinker, the part of the 5.5B parameter checkpoint that is loaded
    n_parameters=4_703_464_448,
    n_embedding_parameters=311_164_928,
    memory_usage_mb=8978,
    max_tokens=32768,
    embed_dim=2048,
    license="apache-2.0",
    reference="https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="Qwen/Qwen2.5-Omni-3B",
    modalities=["text", "image", "audio", "video"],
    model_type=["dense"],
    citation="""
@article{ovisembedding2026,
  author = {{Ovis-Embedding Team}},
  journal = {arXiv preprint arXiv:2609.25165},
  title = {Ovis-Embedding: Pushing the Frontiers of Universal Omni-Modal Embeddings},
  url = {https://arxiv.org/abs/2609.25165},
  year = {2026},
}""",
)
