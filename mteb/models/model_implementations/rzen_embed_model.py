from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import VideoCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.required_dependencies import REQUIRED_DEPENDENCIES

if TYPE_CHECKING:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)

CITATION = """@article{jian_rzenembed_2025,
  title={RzenEmbed: Towards Comprehensive Multimodal Retrieval},
  author={Jian, Weijian and Zhang, Yajun and Liang, Dawei and Xie, Chunyu and He, Yixiao and Leng, Dawei and Yin, Yuhui},
  journal={arXiv preprint arXiv:2510.27350},
  year={2025}
}"""

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Smart visual scaling utility ensuring compatibility with Qwen2-VL patch grids."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / (beta * factor)) * factor
        w_bar = math.floor(width / (beta * factor)) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil((height * beta) / factor) * factor
        w_bar = math.ceil((width * beta) / factor) * factor

    if max(h_bar, w_bar) / min(h_bar, w_bar) > MAX_RATIO:
        logger.warning(
            f"Absolute aspect ratio {max(h_bar, w_bar) / min(h_bar, w_bar):.2f} exceeds limit {MAX_RATIO}. Adjusting aspect ratio."
        )
        if h_bar > w_bar:
            h_bar = w_bar * MAX_RATIO
        else:
            w_bar = h_bar * MAX_RATIO

    return int(h_bar), int(w_bar)


def fetch_image(
    image: Image.Image | torch.Tensor,
    size_factor: int = IMAGE_FACTOR,
) -> Image.Image:
    """Robust image parser supporting PIL Images, paths, and file-like objects."""
    from PIL import Image

    if isinstance(image, Image.Image):
        image_obj = image
    else:
        try:
            image_obj = Image.open(image)
        except Exception as e:
            raise TypeError(
                f"Failed to open image input of type {type(image)}: {e}"
            ) from e

    image_obj = image_obj.convert("RGB")
    h, w = smart_resize(image_obj.height, image_obj.width, factor=size_factor)
    return image_obj.resize((w, h))


class RzenEmbedWrapper(AbsEncoder):
    """Refactored and optimized MTEB Wrapper for qihoo360/RzenEmbed."""

    def __init__(
        self,
        model_name: str = "qihoo360/RzenEmbed",
        revision: str | None = None,
        device: str | None = None,
        max_length: int = 2000,
        # 8 frames, evenly spaced: extract_frames(num_frames=8) in the model card
        # https://huggingface.co/qihoo360/RzenEmbed
        fps: float | None = None,
        max_frames: int | None = None,
        num_frames: int | None = 8,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import (
            AutoConfig,
            AutoProcessor,
            Qwen2VLForConditionalGeneration,
        )

        min_image_tokens = kwargs.get("min_image_tokens", 256)
        max_image_tokens = kwargs.get("max_image_tokens", 1280)
        min_video_tokens = kwargs.get("min_video_tokens", 160)
        max_video_tokens = kwargs.get("max_video_tokens", 180)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.fps = fps
        self.max_frames = max_frames
        self.num_frames = num_frames

        config = AutoConfig.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )
        config.padding_side = "right"
        config.use_cache = False

        torch_dtype = torch.bfloat16 if "cuda" in str(self.device) else torch.float32
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            revision=revision,
            config=config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            revision=revision,
            min_pixels=min_image_tokens * 28 * 28,
            max_pixels=max_image_tokens * 28 * 28,
        )
        self.processor.tokenizer.padding_side = "right"

        self.video_processor = AutoProcessor.from_pretrained(
            model_name,
            revision=revision,
            min_pixels=min_video_tokens * 28 * 28,
            max_pixels=max_video_tokens * 28 * 28,
        )
        self.video_processor.tokenizer.padding_side = "right"

        self.default_instruction = "You are a helpful assistant."

    def _process_images(
        self, images: list[Image.Image | torch.Tensor] | Image.Image | None
    ) -> list[Image.Image]:
        """Maps varying input visual formats cleanly into a normalized list of PIL Images."""
        import torch

        if images is None:
            return []

        if isinstance(images, (list, tuple)):
            flat_list = []
            for img in images:
                flat_list.extend(self._process_images(img))
            return flat_list

        if isinstance(images, torch.Tensor):
            if images.ndim == 4:
                return [fetch_image(frame) for frame in images]
            return [fetch_image(images)]

        return [fetch_image(images)]

    def _prepare_sample(
        self,
        text: str | None,
        visual: list[Image.Image | torch.Tensor] | None,
        instruction: str | None = None,
    ) -> tuple[str, list[Image.Image] | None]:
        """Assembles prompt strings and vision padding tokens matching Qwen2-VL's prompt structure."""
        input_str = ""
        processed_images = None

        if visual is not None:
            processed_images = self._process_images(visual)
            if len(processed_images) > 0:
                input_str += "<|vision_start|><|image_pad|><|vision_end|>" * len(
                    processed_images
                )
            else:
                processed_images = None

        if instruction:
            if text is not None:
                input_str += instruction + text
            else:
                input_str += instruction
        elif text is not None:
            input_str += text

        system_instruction = self.default_instruction
        prompt = (
            f"<|im_start|>system\n{system_instruction}<|im_end|>\n"
            f"<|im_start|>user\n{input_str}<|im_end|>\n"
            f"<|im_start|>assistant\n<|endoftext|>"
        )
        return prompt, processed_images

    def get_task_instruction(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str:
        """Safe retrieval of task instructions to guard against core/task-side AttributeError exceptions."""
        try:
            return super().get_task_instruction(task_metadata, prompt_type)
        except AttributeError:
            if task_metadata.prompt:
                if isinstance(task_metadata.prompt, str):
                    return task_metadata.prompt
                if isinstance(task_metadata.prompt, dict) and prompt_type:
                    return task_metadata.prompt.get(prompt_type.value, "")
            return ""

    def _process_batch_elements(
        self,
        batch: dict[str, Any],
        instruction: str,
    ) -> tuple[list[str], list[Image.Image] | None]:
        """Assembles prompt strings and collects visual frame sequences for a single batch."""
        from PIL import Image

        texts = batch.get("text")
        images = batch.get("image")
        videos = batch.get("video")

        batch_size = len(texts or images or videos or [])
        input_texts = []
        batch_images = []

        for i in range(batch_size):
            t = texts[i] if texts is not None else None

            sample_visuals = []
            if images is not None and i < len(images) and images[i] is not None:
                sample_visuals.append(images[i])
            if videos is not None and i < len(videos) and videos[i] is not None:
                # the model card passes a video as a list of frame images
                # https://huggingface.co/qihoo360/RzenEmbed
                sample_visuals.extend(
                    Image.fromarray(frame.permute(1, 2, 0).cpu().numpy())
                    for frame in videos[i]
                )

            v = sample_visuals if sample_visuals else None

            prompt, processed_visuals = self._prepare_sample(
                t, v, instruction=instruction
            )
            input_texts.append(prompt)
            if processed_visuals is not None:
                batch_images.extend(processed_visuals)

        batch_images_out = batch_images if batch_images else None
        return input_texts, batch_images_out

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
        """Main entry point orchestrating text, image, video and joint multi-modality encoding."""
        import torch

        with torch.no_grad():
            has_video = "video" in inputs.dataset.features

            # mteb's dataloaders always set their own collate_fn, so attach the
            # video collator unconditionally (it was never applied before)
            if has_video:
                inputs.collate_fn = VideoCollator(
                    target_sampling_rate=16000,
                    fps=self.fps,
                    max_frames=self.max_frames,
                    num_frames=self.num_frames,
                )

            instruction = self.get_task_instruction(task_metadata, prompt_type)

            all_embeddings = []

            for batch in tqdm(inputs, desc="RzenEmbed Processing"):
                input_texts, batch_images = self._process_batch_elements(
                    batch, instruction
                )

                inputs_tokenized = (
                    self.video_processor if has_video else self.processor
                )(
                    text=input_texts,
                    images=batch_images,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                inputs_tokenized = {
                    k: v.to(self.device) for k, v in inputs_tokenized.items()
                }

                inputs_embeds = self.model.get_input_embeddings()(
                    inputs_tokenized["input_ids"]
                )
                pixel_values = inputs_tokenized.get("pixel_values")

                if pixel_values is not None:
                    pixel_values = pixel_values.type(
                        self.model.model.visual.get_dtype()
                    )
                    image_embeds = self.model.model.visual(
                        pixel_values, grid_thw=inputs_tokenized["image_grid_thw"]
                    )

                    if not isinstance(image_embeds, torch.Tensor):
                        image_embeds = (
                            image_embeds.pooler_output
                            if hasattr(image_embeds, "pooler_output")
                            else image_embeds[-1]
                        )
                    image_embeds = image_embeds.to(inputs_embeds.device)

                    image_mask = (
                        inputs_tokenized["input_ids"]
                        == self.model.config.image_token_id
                    )
                    inputs_embeds[image_mask] = image_embeds

                outputs = self.model.model(
                    input_ids=None,
                    position_ids=inputs_tokenized.get("position_ids"),
                    attention_mask=inputs_tokenized.get("attention_mask"),
                    inputs_embeds=inputs_embeds,
                )

                attention_mask = inputs_tokenized["attention_mask"]
                if attention_mask[:, -1].sum() == attention_mask.shape[0]:
                    embeddings = outputs.last_hidden_state[:, -1]
                else:
                    embeddings = outputs.last_hidden_state[
                        torch.arange(
                            len(input_texts), device=outputs.last_hidden_state.device
                        ),
                        attention_mask.sum(dim=1) - 1,
                    ]

                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                all_embeddings.append(embeddings.cpu().to(torch.float32))

            return np.concatenate([emb.numpy() for emb in all_embeddings], axis=0)


RZEN_TRAINING_DATA = {
    # Stage 1: Multimodal Continual Pre-training (Text retrieval)
    "MSMARCO",
    "NQ",
    "HotpotQA",
    "FEVER",
    # Not in MTEB: TriviaQA, SQuAD, AllNLI, LAION-2B, ShareGPT4V, MegaPairs
    # Stage 2: Fine-Tuning (MMEB-v2 train & classification datasets)
    "HatefulMemesI2TRetrieval",
    "HatefulMemesT2IRetrieval",
    "VOC2007",
    # MMEB-train overlaps:
    "CIRRIT2IRetrieval",
    "FashionIQIT2IRetrieval",
    "MSCOCOI2TRetrieval",
    "MSCOCOT2IRetrieval",
    "NIGHTSI2IRetrieval",
    "OKVQAIT2TRetrieval",
    "OVENIT2ITRetrieval",
    "OVENIT2TRetrieval",
    "SUN397",
    "SUN397ZeroShot",
    "VisualNewsI2TRetrieval",
    "VisualNewsT2IRetrieval",
    "WebQAT2ITRetrieval",
    "WebQAT2TRetrieval",
    # Not in MTEB: N24News, mmE5-synthetic, VideoChat-Flash
}


rzen_embed = ModelMeta(
    loader=RzenEmbedWrapper,
    name="qihoo360/RzenEmbed",
    model_type=["dense"],
    languages=["eng-Latn", "zho-Hans"],
    revision="ea95c339008f9639420fcb33ba2ba606ea94be78",
    release_date="2025-11-06",
    modalities=["image", "video", "text"],
    n_parameters=8_291_375_616,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=16584,
    embed_dim=3584,
    license="mit",
    open_weights=True,
    max_tokens=32768,
    reference="https://huggingface.co/qihoo360/RzenEmbed",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/TIGER-Lab/MMEB-train, https://huggingface.co/datasets/intfloat/mmE5-synthetic",
    training_datasets=RZEN_TRAINING_DATA,
    citation=CITATION,
    extra_requirements_groups=["qwen-vl-utils"],
    required_dependencies=REQUIRED_DEPENDENCIES["qwen-vl"],
)
