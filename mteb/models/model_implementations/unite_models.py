from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from tqdm.autonotebook import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import VideoCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader
    from transformers import PretrainedConfig, PreTrainedModel

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)

UNITE_CITATION = """@inproceedings{kong_modality_2025,
  author = {Kong, Fanheng and Zhang, Jingyuan and Liu, Yahui and Zhang, Hongzhi and Feng, Shi and Yang, Xiaocui and Wang, Daling and Tian, Yu and Bi, Wei and Zhang, Fuzheng and Zhou, Guorui},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  doi = {10.1145/3767308.3836506},
  month = {Nov},
  pages = {4155–4164},
  publisher = {ACM},
  title = {Modality Curation: Building Universal Embeddings for Advanced Multimodal Information Retrieval},
  url = {https://doi.org/10.1145/3767308.3836506},
  year = {2026},
}"""

# Vendored from https://github.com/friedrichor/UNITE/blob/main/inference/modeling_unite.py
# The HF repos ship no auto_map, so trust_remote_code is not available.
# Two lines differ from upstream, both required by the transformers >=4.52
# Qwen2VL refactor; each is marked inline.


def _build_unite_model(
    model_name: str, revision: str | None, **kwargs: Any
) -> PreTrainedModel:
    import torch
    from transformers import Qwen2VLForConditionalGeneration

    class UniteQwen2VL(Qwen2VLForConditionalGeneration):
        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__(config)
            self.normalize = True

        def forward(  # noqa: PLR0913, PLR0917 - signature mirrors upstream Qwen2VLForConditionalGeneration
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,  # noqa: ANN401 -- transformers Cache object
            inputs_embeds: torch.Tensor | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            pooling_mask: torch.Tensor | None = None,
            **unused: Any,
        ) -> torch.Tensor:
            if inputs_embeds is None:
                # Upstream: self.model.embed_tokens(input_ids).
                # tf>=4.52 moved embed_tokens under self.model.language_model.
                inputs_embeds = self.get_input_embeddings()(input_ids)
                if pixel_values is not None:
                    pixel_values = pixel_values.type(self.visual.get_dtype())
                    image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                    mask = (
                        (input_ids == self.config.image_token_id)
                        .unsqueeze(-1)
                        .expand_as(inputs_embeds)
                        .to(inputs_embeds.device)
                    )
                    image_embeds = image_embeds.to(
                        inputs_embeds.device, inputs_embeds.dtype
                    )
                    inputs_embeds = inputs_embeds.masked_scatter(mask, image_embeds)
                if pixel_values_videos is not None:
                    pixel_values_videos = pixel_values_videos.type(
                        self.visual.get_dtype()
                    )
                    video_embeds = self.visual(
                        pixel_values_videos, grid_thw=video_grid_thw
                    )
                    mask = (
                        (input_ids == self.config.video_token_id)
                        .unsqueeze(-1)
                        .expand_as(inputs_embeds)
                        .to(inputs_embeds.device)
                    )
                    video_embeds = video_embeds.to(
                        inputs_embeds.device, inputs_embeds.dtype
                    )
                    inputs_embeds = inputs_embeds.masked_scatter(mask, video_embeds)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(inputs_embeds.device)

            # Upstream: self.model(...), which was the text decoder in tf 4.47.
            # In tf>=4.52 that name is the multimodal wrapper and would recompute
            # position ids via get_rope_index; language_model is the 4.47 self.model.
            outputs = self.model.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
            )

            pooling_mask = attention_mask if pooling_mask is None else pooling_mask
            h = outputs.last_hidden_state
            left_padding = pooling_mask[:, -1].sum() == pooling_mask.shape[0]
            if left_padding:
                embeddings = h[:, -1]
            else:
                idx = pooling_mask.sum(dim=1) - 1
                embeddings = h[torch.arange(h.shape[0], device=h.device), idx]
            if self.normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            return embeddings.contiguous()

    return UniteQwen2VL.from_pretrained(model_name, revision=revision, **kwargs)


class UniteWrapper(AbsEncoder):
    def __init__(  # noqa: PLR0913, PLR0917 - video sampling options are configurable
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        min_image_tokens: int = 256,
        max_image_tokens: int = 1280,
        fps: float | None = None,
        max_frames: int | None = None,
        # 32 fixed frames: an mteb pick among UNITE's eval counts (48 for
        # retrieval, 32 for CaReBench, 16 for CoVR)
        # https://github.com/friedrichor/UNITE/blob/main/eval/task_config.py
        num_frames: int | None = 32,
        target_sampling_rate: int = 16000,
        video_max_pixels: int = 360 * 420,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fps = fps
        self.max_frames = max_frames
        self.num_frames = num_frames
        self.target_sampling_rate = target_sampling_rate
        self.video_max_pixels = video_max_pixels

        self.model = _build_unite_model(
            model_name,
            revision,
            torch_dtype=torch.bfloat16,
        )
        self.model.eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            revision=revision,
            min_pixels=min_image_tokens * 28 * 28,
            max_pixels=max_image_tokens * 28 * 28,
        )

        # UNITE's reference inference caps video at 360*420 via qwen_vl_utils, well
        # below the image budget. tf>=5 exposes this as video_processor.size; on
        # older versions the video branch shares the image processor settings.
        vp = getattr(self.processor, "video_processor", None)
        if vp is not None:
            size = dict(getattr(vp, "size", None) or {})
            size["longest_edge"] = video_max_pixels
            # qwen_vl_utils' VIDEO_MIN_PIXELS, which the reference uses (it sets
            # no video min_pixels)
            # https://github.com/friedrichor/UNITE/blob/main/inference/inference_demo.py
            size["shortest_edge"] = 128 * 28 * 28
            vp.size = size

    @staticmethod
    def _suffix(has_text: bool, has_image: bool, has_video: bool) -> str:
        if has_video and has_text:
            return "\nSummary above sentence and video in one word:"
        if has_video:
            return "\nSummary above video in one word:"
        if has_image and has_text:
            return "\nSummary above sentence and image in one word:"
        if has_image:
            return "\nSummary above image in one word:"
        return "\nSummary above sentence in one word:"

    def _build_prompt(
        self, text: str | None = None, has_image: bool = False, has_video: bool = False
    ) -> str:
        content = []
        if has_video:
            content.append({"type": "video", "video": ""})
        elif has_image:
            content.append({"type": "image", "image": ""})
        if text:
            content.append({"type": "text", "text": text})
        content.append(
            {"type": "text", "text": self._suffix(bool(text), has_image, has_video)}
        )
        messages = [{"role": "user", "content": content}]
        return (
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            + "<|endoftext|>"
        )

    def _embed_batch(
        self,
        texts: list[str] | None = None,
        images: list[Image.Image] | None = None,
        videos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch

        n = len(texts or images or videos)
        prompts = [
            self._build_prompt(
                text=texts[i] if texts is not None else None,
                has_image=images is not None,
                has_video=videos is not None,
            )
            for i in range(n)
        ]
        inputs = self.processor(
            text=prompts,
            images=list(images) if images is not None else None,
            videos=list(videos) if videos is not None else None,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            return self.model(**inputs)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        if "video" in inputs.dataset.features:
            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.target_sampling_rate,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
            )

        all_embeddings = []
        for batch in tqdm(inputs, disable=not show_progress_bar, desc="UNITE Encoding"):
            texts = batch.get("text")
            images = batch.get("image")
            videos = batch.get("video")
            emb = self._embed_batch(texts=texts, images=images, videos=videos)
            all_embeddings.append(emb.float().cpu())
        return torch.cat(all_embeddings, dim=0)


unite_training_datasets = set(
    # Stage 1, retrieval adaptation: friedrichor/Unite-Base-Retrieval-Train
    # (includes Tarsier2-Recap-585K video captions)
    # Stage 2, instruction tuning: TIGER-Lab/MMEB-train
    # Following the VLM2Vec precedent, MMEB-train components are not enumerated
    # here even though mteb ships tasks matching several of them.
)


unite_base_qwen2vl_2b = ModelMeta(
    loader=UniteWrapper,
    name="friedrichor/Unite-Base-Qwen2-VL-2B",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="850056e7a4b4129768e1c76795eac3c4331de76d",
    release_date="2025-05-28",
    modalities=["image", "text", "video"],
    n_parameters=2_208_985_600,
    n_embedding_parameters=233_373_696,
    memory_usage_mb=8427,
    embed_dim=1536,
    license="apache-2.0",
    max_tokens=32768,
    reference="https://huggingface.co/friedrichor/Unite-Base-Qwen2-VL-2B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "safetensors", "Transformers"],
    use_instructions=False,
    public_training_code="https://github.com/friedrichor/UNITE",
    public_training_data="https://huggingface.co/datasets/friedrichor/Unite-Base-Retrieval-Train",
    training_datasets=unite_training_datasets,
    adapted_from="Qwen/Qwen2-VL-2B-Instruct",
    citation=UNITE_CITATION,
    extra_requirements_groups=["transformers<5"],
)
