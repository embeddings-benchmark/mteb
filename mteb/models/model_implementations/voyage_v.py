from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import FramesCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    from PIL import Image
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.models_protocols import EncoderProtocol
    from mteb.types import Array, BatchedInput

logger = logging.getLogger(__name__)

# Video limits of voyage-multimodal-3.5, from
# https://docs.voyageai.com/docs/multimodal-embeddings and
# https://docs.voyageai.com/reference/multimodal-embeddings-api :
# each video is at most 20 MB, 1 token per 1120 video pixels, at most 32,000
# tokens per input and 320,000 tokens per request. Videos are sent as MP4.
VOYAGE_VIDEO_MAX_BYTES = 20 * 1024 * 1024
VOYAGE_VIDEO_PIXELS_PER_TOKEN = 1120
VOYAGE_MAX_TOKENS_PER_INPUT = 32000
VOYAGE_MAX_TOKENS_PER_REQUEST = 320000
# Voyage does not document a frame sampling rate. We sample at 2 FPS and cap at 64 frames, the
# same as the other omni models in the cinematic grid (LCO, e5-omni, BidirLM, nemotron).
VOYAGE_VIDEO_FPS = 2.0
VOYAGE_MAX_VIDEO_FRAMES = 64
# 90% of the documented per-input token limit, as a safety margin.
VOYAGE_VIDEO_TOKEN_BUDGET = int(VOYAGE_MAX_TOKENS_PER_INPUT * 0.9)
# Videos per request: 320,000 / 32,000 tokens per input = 10 at the very most.
VOYAGE_VIDEO_REQUEST_BATCH_SIZE = 4


def _downsample_image(
    image: Image.Image, max_pixels: int = 16000000, target_longest_side: int = 4000
) -> Image.Image:
    """If image pixel > max_pixels, downsample it to target_longest_side while keeping the width height ratio.

    Returns:
        The downsampled image.
    """
    from PIL.Image import Resampling

    width, height = image.size
    pixels = width * height

    if pixels > max_pixels:
        if width > height:
            new_width = target_longest_side
            new_height = int(height * (target_longest_side / width))
        else:
            new_height = target_longest_side
            new_width = int(width * (target_longest_side / height))

        new_size = (new_width, new_height)
        logger.info(
            f"Downsampling image from {width}x{height} to {new_width}x{new_height}"
        )
        return image.resize(new_size, Resampling.LANCZOS)
    if width > height:
        if width > 10000:
            logger.error("Processing extremely wide images.")
            return image.resize((10000, height), Resampling.LANCZOS)
    elif height > 10000:
        logger.error("Processing extremely high images.")
        return image.resize((width, 10000), Resampling.LANCZOS)
    return image


def _voyage_video_frames_fit(frames: Any) -> Any:  # noqa: ANN401
    """Downscale ``[T, C, H, W]`` frames so they fit Voyage's per-input token budget.

    Returns:
        The frames, unchanged if the estimated token count (1 token per 1120
        pixels) is within budget, else spatially downscaled (aspect kept).
    """
    from torch.nn import functional as F

    n_frames, _, height, width = frames.shape
    max_pixels_per_frame = (
        VOYAGE_VIDEO_TOKEN_BUDGET * VOYAGE_VIDEO_PIXELS_PER_TOKEN // n_frames
    )
    if height * width <= max_pixels_per_frame:
        return frames
    scale = (max_pixels_per_frame / (height * width)) ** 0.5
    new_h = max(2, int(height * scale) // 2 * 2)
    new_w = max(2, int(width * scale) // 2 * 2)
    logger.info(f"Downscaling video frames from {width}x{height} to {new_w}x{new_h}")
    return F.interpolate(
        frames.float(), size=(new_h, new_w), mode="bilinear", antialias=True
    ).round()


def _voyage_video_from_frames(frames: Any, *, model: str, fps: float) -> Any:  # noqa: ANN401
    """Convert ``[T, C, H, W]`` RGB frames to a ``voyageai.video_utils.Video`` (MP4).

    Frames are downscaled to the token budget, encoded as H.264 MP4 and, if the
    file exceeds Voyage's 20 MB limit, downscaled further until it fits.

    Returns:
        A ``voyageai.video_utils.Video`` holding MP4 bytes. ffmpeg is not needed.
    """
    from torch.nn import functional as F
    from voyageai.video_utils import Video

    from mteb.models.model_implementations.google_gemini import _video_to_mp4_bytes

    if frames.shape[0] == 1:
        # Voyage rejects a one-frame MP4 as "invalid or corrupt" (seen on a 0.57 s CameraBench clip)
        frames = frames.repeat(2, 1, 1, 1)
    frames = _voyage_video_frames_fit(frames)
    for _ in range(8):
        data = _video_to_mp4_bytes(frames, fps=fps)
        if len(data) <= VOYAGE_VIDEO_MAX_BYTES:
            return Video(data, model=model, mime_type="video/mp4")
        height, width = frames.shape[2:4]
        new_size = (
            max(2, int(height * 0.75) // 2 * 2),
            max(2, int(width * 0.75) // 2 * 2),
        )
        logger.info(f"Video MP4 is {len(data)} bytes, downscaling to {new_size}")
        frames = F.interpolate(
            frames.float(), size=new_size, mode="bilinear", antialias=True
        ).round()
    raise ValueError("Could not encode video below Voyage's 20 MB limit")


def voyage_v_loader(model_name: str, **kwargs: Any) -> EncoderProtocol:
    import torch
    import voyageai
    from tenacity import (
        retry,
        retry_if_not_exception_type,
        stop_after_attempt,
        wait_exponential,
    )

    class VoyageMultiModalModelWrapper(AbsEncoder):
        def __init__(
            self,
            model_name: str,
            **kwargs: Any,
        ):
            self.model_name = model_name.split("/")[-1]  # noqa: PLC0207
            self.output_dimension = kwargs.get("output_dimension")
            self.vo = voyageai.Client()

        @retry(
            stop=stop_after_attempt(6),  # Stop after 6 attempts
            wait=wait_exponential(multiplier=1, max=60),  # Exponential backoff
            # a rejected request (bad input) fails the same way every time: do not retry it
            retry=retry_if_not_exception_type(voyageai.error.InvalidRequestError),
        )
        def _multimodal_embed(
            self,
            inputs: list[list[Any]],
            model: str,
            input_type: str | None,
        ) -> Any:  # noqa: ANN401 -- voyageai response object; voyageai is untyped
            extra = (
                {"output_dimension": self.output_dimension}
                if self.output_dimension is not None
                else {}
            )
            return self.vo.multimodal_embed(
                inputs, model=model, input_type=input_type, **extra
            )

        def get_text_embeddings(
            self,
            texts: DataLoader[BatchedInput],
            show_progress_bar: bool = True,
            prompt_type: PromptType | None = None,
            input_type: Literal["document", "query"] | None = None,
            **kwargs: Any,
        ) -> Array:
            if input_type is None and prompt_type is not None:
                if prompt_type == PromptType.document:
                    input_type = "document"
                elif prompt_type == PromptType.query:
                    input_type = "query"

            all_text_embeddings = []

            for batch in tqdm(
                texts, disable=not show_progress_bar, desc="Text Encoding"
            ):
                batch_texts = [[text] for text in batch["text"]]

                # with retry mechanism
                embeddings = self._multimodal_embed(
                    batch_texts, model=self.model_name, input_type=input_type
                ).embeddings
                all_text_embeddings.append(torch.tensor(embeddings))
            all_text_embeddings = torch.vstack(all_text_embeddings)
            return all_text_embeddings

        def get_image_embeddings(
            self,
            images: DataLoader[BatchedInput],
            show_progress_bar: bool = True,
            prompt_type: PromptType | None = None,
            input_type: Literal["document", "query"] | None = None,
            **kwargs: Any,
        ) -> Array:
            if input_type is None and prompt_type is not None:
                if prompt_type == PromptType.document:
                    input_type = "document"
                elif prompt_type == PromptType.query:
                    input_type = "query"

            all_image_embeddings = []

            for batch in tqdm(
                images, disable=not show_progress_bar, desc="Image Encoding"
            ):
                batch_images = [[_downsample_image(image)] for image in batch["image"]]
                embeddings = self._multimodal_embed(
                    batch_images, model=self.model_name, input_type=input_type
                ).embeddings
                all_image_embeddings.append(torch.tensor(embeddings))
            all_image_embeddings = torch.vstack(all_image_embeddings)
            return all_image_embeddings

        def _encode_with_video(
            self,
            inputs: DataLoader[BatchedInput],
            *,
            input_type: str,
            show_progress_bar: bool,
        ) -> Array:
            """Embed rows containing video, optionally with text and/or image.

            Each row becomes one interleaved input ``[text, image, Video]``
            (text first, as in Voyage's documentation example).

            Returns:
                One embedding per row.
            """
            if self.model_name != "voyage-multimodal-3.5":
                raise ValueError(
                    f"Video input is only supported by voyage-multimodal-3.5, got {self.model_name}"
                )
            inputs.collate_fn = FramesCollator(
                fps=VOYAGE_VIDEO_FPS, max_frames=VOYAGE_MAX_VIDEO_FRAMES, min_frames=2
            )
            features = inputs.dataset.features
            all_embeddings = []
            for batch in tqdm(
                inputs, disable=not show_progress_bar, desc="Video Encoding"
            ):
                rows: list[list[Any]] = []
                for i in range(len(batch["video"])):
                    item: list[Any] = []
                    if "text" in features and batch["text"][i] is not None:
                        item.append(batch["text"][i])
                    if "image" in features and batch["image"][i] is not None:
                        item.append(_downsample_image(batch["image"][i]))
                    item.append(
                        _voyage_video_from_frames(
                            batch["video"][i],
                            model=self.model_name,
                            fps=VOYAGE_VIDEO_FPS,
                        )
                    )
                    rows.append(item)
                # small requests: 32k tokens per video and 320k tokens per request
                for start in range(0, len(rows), VOYAGE_VIDEO_REQUEST_BATCH_SIZE):
                    embeddings = self._multimodal_embed(
                        rows[start : start + VOYAGE_VIDEO_REQUEST_BATCH_SIZE],
                        model=self.model_name,
                        input_type=input_type,
                    ).embeddings
                    all_embeddings.append(torch.tensor(embeddings))
            return torch.vstack(all_embeddings)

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
            input_type = "document"  # default
            if prompt_type is not None:
                if prompt_type == PromptType.document:
                    input_type = "document"
                elif prompt_type == PromptType.query:
                    input_type = "query"

            if "video" in inputs.dataset.features:
                return self._encode_with_video(
                    inputs,
                    input_type=input_type,
                    show_progress_bar=show_progress_bar,
                )

            text_embeddings = None
            image_embeddings = None

            interleaved_embeddings = []
            if "text" in inputs.dataset.features and "image" in inputs.dataset.features:
                for batch in tqdm(
                    inputs, disable=not show_progress_bar, desc="Interleaved Encoding"
                ):
                    batch_images = [
                        _downsample_image(image) for image in batch["image"]
                    ]
                    batch_texts = batch["text"]
                    interleaved_inputs = [
                        [text, image]
                        for image, text in zip(batch_images, batch_texts, strict=True)
                    ]
                    embeddings = self._multimodal_embed(
                        interleaved_inputs,
                        model=self.model_name,
                        input_type=input_type,
                    ).embeddings
                    interleaved_embeddings.append(torch.tensor(embeddings))
                interleaved_embeddings = torch.vstack(interleaved_embeddings)
                return interleaved_embeddings
            if "text" in inputs.dataset.features:
                text_embeddings = self.get_text_embeddings(
                    inputs, input_type=input_type
                )
            elif "image" in inputs.dataset.features:
                image_embeddings = self.get_image_embeddings(
                    inputs, input_type=input_type
                )

            if text_embeddings is not None:
                return text_embeddings
            if image_embeddings is not None:
                return image_embeddings
            raise ValueError

    return VoyageMultiModalModelWrapper(model_name, **kwargs)


voyage_v = ModelMeta(
    loader=voyage_v_loader,
    name="mongodb/voyage-multimodal-3",
    model_type=["dense"],
    languages=[],  # Unknown
    revision="1",
    release_date="2024-11-10",
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    max_tokens=32768,
    embed_dim=1024,
    license="mit",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    modalities=["image", "text"],
    open_weights=False,
    public_training_code=None,
    public_training_data=None,
    reference="https://huggingface.co/voyageai/voyage-multimodal-3",
    use_instructions=None,
    training_datasets=set(),  # No overlap with MTEB according to Voyage, could overlap with MIEB, didn't ask
    # voyageai needs zstandard, which has no Python 3.15 wheels
    extra_requirements_groups=[
        "voyageai>0.3.0,<2.0.0; python_version < '3.15'",
        "tenacity>9.0.0",
    ],
)


voyage_multimodal_3_5 = ModelMeta(
    loader=voyage_v_loader,
    name="mongodb/voyage-multimodal-3.5",
    model_type=["dense"],
    languages=[],  # Unknown
    revision="1",
    release_date="2026-01-15",
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    max_tokens=32000,
    embed_dim=[256, 512, 1024, 2048],
    license=None,
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    modalities=["image", "text", "video"],
    open_weights=False,
    public_training_code=None,
    public_training_data=None,
    reference="https://docs.voyageai.com/docs/multimodal-embeddings",
    use_instructions=None,
    training_datasets=set(),  # Unknown
    extra_requirements_groups=[
        "voyageai>=0.3.7,<2.0.0",
        "tenacity>9.0.0",
        "torchcodec",
    ],
)
