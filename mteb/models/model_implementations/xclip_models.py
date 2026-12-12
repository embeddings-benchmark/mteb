from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import FramesCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


class XCLIPModel(AbsEncoder):
    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        num_frames: int = 8,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        from transformers import XCLIPModel as HFXCLIPModel
        from transformers import XCLIPProcessor

        self.model_name = model_name
        self.device = device
        self.num_frames = num_frames
        self.model = HFXCLIPModel.from_pretrained(model_name, revision=revision).to(
            self.device
        )
        self.model.eval()
        self.processor = XCLIPProcessor.from_pretrained(model_name, revision=revision)

    def get_text_embeddings(
        self,
        texts: DataLoader[BatchedInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        with torch.no_grad():
            all_embeddings = []

            for batch in tqdm(
                texts, disable=not show_progress_bar, desc="Text Encoding"
            ):
                inputs = self.processor(
                    text=batch["text"],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                text_features = self.model.get_text_features(**inputs)
                if hasattr(text_features, "pooler_output"):
                    text_features = text_features.pooler_output
                all_embeddings.append(text_features.cpu())

            return torch.cat(all_embeddings, dim=0)

    def get_video_embeddings(
        self,
        videos: DataLoader[BatchedInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        with torch.no_grad():
            all_embeddings = []

            for batch in tqdm(
                videos, disable=not show_progress_bar, desc="Video Encoding"
            ):
                # XCLIPProcessor.__call__ doesn't route videos correctly;
                # use image_processor directly which returns pixel_values.
                # Collator returns [N, C, H, W] tensors; image_processor
                # expects [H, W, C] numpy frames.
                # transformers 4.x only accepts a batch as a list of videos, each
                # a list of [H, W, C] frames (a list of 4D arrays fails there).
                video_list = [
                    list(
                        v.permute(0, 2, 3, 1).numpy()
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for v in batch["video"]
                ]
                inputs = self.processor.image_processor(
                    video_list,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                # Same steps as XCLIPModel.get_video_features, but with an explicit
                # return_dict: on transformers 4.x it calls self.mit without one, so
                # mit returns a tuple and `.pooler_output` raises AttributeError.
                pixel_values = inputs["pixel_values"]
                batch_size, num_frames, channels, height, width = pixel_values.shape
                vision_outputs = self.model.vision_model(
                    pixel_values=pixel_values.reshape(-1, channels, height, width),
                    return_dict=True,
                )
                frame_embeds = self.model.visual_projection(
                    vision_outputs.pooler_output
                )
                video_features = self.model.mit(
                    frame_embeds.view(batch_size, num_frames, -1), return_dict=True
                ).pooler_output
                all_embeddings.append(video_features.cpu())

            return torch.cat(all_embeddings, dim=0)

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
        has_text = "text" in inputs.dataset.features
        has_video = "video" in inputs.dataset.features

        if has_video:
            inputs.collate_fn = FramesCollator(num_frames=self.num_frames)

        text_embeddings = None
        video_embeddings = None

        if has_text:
            text_embeddings = self.get_text_embeddings(inputs, **kwargs)
        if has_video:
            video_embeddings = self.get_video_embeddings(inputs, **kwargs)

        if text_embeddings is not None and video_embeddings is not None:
            if len(text_embeddings) != len(video_embeddings):
                raise ValueError(
                    "The number of texts and videos must have the same length"
                )
            return text_embeddings + video_embeddings
        if text_embeddings is not None:
            return text_embeddings
        if video_embeddings is not None:
            return video_embeddings

        raise ValueError(
            f"No supported modality found in dataset features: {list(inputs.dataset.features.keys())}"
        )


XCLIP_CITATION = """
@inbook{ni_expanding_2022,
  author = {Ni, Bolin and Peng, Houwen and Chen, Minghao and Zhang, Songyang and Meng, Gaofeng and Fu, Jianlong and Xiang, Shiming and Ling, Haibin},
  booktitle = {Computer Vision – ECCV 2022},
  doi = {10.1007/978-3-031-19772-7_1},
  isbn = {9783031197727},
  issn = {1611-3349},
  pages = {1–18},
  publisher = {Springer Nature Switzerland},
  title = {Expanding Language-Image Pretrained Models for General Video Recognition},
  url = {https://doi.org/10.1007/978-3-031-19772-7_1},
  year = {2022},
}"""

_XCLIP_COMMON = dict(
    model_type=["dense"],
    languages=["eng-Latn"],
    release_date="2022-08-04",
    modalities=["video", "text"],
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers"],
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets={
        "Kinetics400V",
        "Kinetics400VA",
        "Kinetics400ZeroShot",
        "Kinetics400VAZeroShot",
    },
    citation=XCLIP_CITATION,
)

xclip_base_patch32 = ModelMeta(
    loader=XCLIPModel,
    name="microsoft/xclip-base-patch32",
    revision="a2e27a78a2b5d802e894b8a1ef14f3a8ce490963",
    n_parameters=196_585_855,
    n_embedding_parameters=1_048_576,
    memory_usage_mb=750,
    max_tokens=77,
    embed_dim=512,
    reference="https://huggingface.co/microsoft/xclip-base-patch32",
    # 8 frames: num_frames=8
    # https://huggingface.co/microsoft/xclip-base-patch32/blob/main/config.json
    loader_kwargs=dict(num_frames=8),
    **_XCLIP_COMMON,
)

xclip_base_patch16 = ModelMeta(
    loader=XCLIPModel,
    name="microsoft/xclip-base-patch16",
    revision="d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6",
    n_parameters=194_929_426,
    n_embedding_parameters=1_048_576,
    memory_usage_mb=743,
    max_tokens=77,
    embed_dim=512,
    reference="https://huggingface.co/microsoft/xclip-base-patch16",
    loader_kwargs=dict(num_frames=8),
    **_XCLIP_COMMON,
)

xclip_large_patch14 = ModelMeta(
    loader=XCLIPModel,
    name="microsoft/xclip-large-patch14",
    revision="a9dd1429a16cf305df2aaea232d5e8dceba1c675",
    n_parameters=575_673_934,
    n_embedding_parameters=2_162_688,
    memory_usage_mb=2196,
    max_tokens=77,
    embed_dim=768,
    reference="https://huggingface.co/microsoft/xclip-large-patch14",
    loader_kwargs=dict(num_frames=8),
    **_XCLIP_COMMON,
)
