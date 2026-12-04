"""Mistral Multimodal Embed ("Clipstral"): a dual encoder for text, images and videos.

Usage follows the "Using Transformers" section of the model card and the remote code
shipped with the weights (paths below are relative to the pinned revision):
https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff

The model takes no prompts or instructions (config_sentence_transformers.json has
empty `prompts`), and queries and documents are embedded the same way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb._requires_package import requires_package
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import FramesCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


def _resolve_device(device: str | int | torch.device | None) -> torch.device:
    import torch

    if device is not None:
        # mteb's CLI may pass an int index, torch.device normalises it
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MistralMultimodalEmbedWrapper(AbsEncoder):
    """Text, image and video embeddings from the model's three `get_*_features` methods."""

    def __init__(
        self,
        model_name: str,
        revision: str | None,
        device: str | int | torch.device | None = None,
        # Longest image side: `size` in preprocessor_config.json
        image_size: int = 448,
        # Longest frame side: `video_processor.size.longest_edge` in
        # processor_config.json, and the "Videos" snippet of the model card
        video_size: int = 224,
        # `transform` in preprocessor_config.json (also "squash" and "center_crop")
        transform: str = "keep_ratio",
        # `video_processor.num_frames` in processor_config.json; the model was
        # trained and evaluated with 16 frames per clip (paper, Sec. 3.2.2 and 4.1)
        num_frames: int = 16,
        # The text tower has no fixed context limit and the authors never truncate
        # (`processing_kwargs.text.truncation` is false in sentence_bert_config.json).
        # Set a limit only to bound memory on very long documents.
        max_text_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        # The processors resize with OpenCV (see below). No extra is declared for it,
        # because one more extra pushes uv.lock over GitHub's 100 MB file limit.
        requires_package(self, "cv2", model_name, "pip install opencv-python-headless")
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.model_name = model_name
        self.num_frames = num_frames
        self.max_text_tokens = max_text_tokens
        self.device = _resolve_device(device)
        # bfloat16 on GPU, float32 on CPU, as in the model card (README.md:170)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        # The model code lives in the model repository; it is loaded at the pinned revision.
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                revision=revision,
                trust_remote_code=True,
                dtype=self.dtype,
            )
            .eval()
            .to(self.device)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )
        # Both processors resize with OpenCV INTER_AREA, as in training
        # (`use_cv2_resize` in preprocessor_config.json, image_transforms.py:48).
        self.image_processor = AutoImageProcessor.from_pretrained(
            model_name,
            revision=revision,
            trust_remote_code=True,
            size=image_size,
            transform=transform,
        )
        self.video_processor = AutoImageProcessor.from_pretrained(
            model_name,
            revision=revision,
            trust_remote_code=True,
            size=video_size,
            transform=transform,
        )

    def _embed_texts(self, texts: list[str]) -> torch.Tensor:
        # The tokenizer adds BOS and EOS and pads on the right; the embedding is
        # read at the EOS token (modeling_mistral_contrastive.py:362).
        truncation: dict[str, Any] = (
            {"truncation": True, "max_length": self.max_text_tokens}
            if self.max_text_tokens is not None
            else {}
        )
        tokens = self.tokenizer(
            texts, padding=True, return_tensors="pt", **truncation
        ).to(self.device)
        return self.model.get_text_features(tokens.input_ids, tokens.attention_mask)

    def _embed_images(self, images: list[Image.Image]) -> torch.Tensor:
        # `keep_ratio` gives one tensor per image, each with its own size; the model
        # takes them as a list (modeling_mistral_contrastive.py:450).
        pixel_values = self.image_processor(images)["pixel_values"]
        if isinstance(pixel_values, list):
            pixel_values = [
                p.to(device=self.device, dtype=self.dtype) for p in pixel_values
            ]
        else:  # "squash" and "center_crop" give one stacked tensor
            pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        return self.model.get_image_features(pixel_values)

    def _embed_videos(self, videos: list[torch.Tensor]) -> torch.Tensor:
        import torch

        # Each clip is a uint8 (T, 3, H, W) tensor of sampled frames. The same
        # transform is applied to every frame, and each clip is encoded on its own
        # (modeling_mistral_contrastive.py:528), so clips may differ in size.
        clips = [
            torch.stack(list(self.video_processor(frames)["pixel_values"])).to(
                device=self.device, dtype=self.dtype
            )
            for frames in videos
        ]
        return self.model.get_video_features(clips)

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

        features = inputs.dataset.features
        has_text = "text" in features
        has_image = "image" in features
        has_video = "video" in features
        if not (has_text or has_image or has_video):
            raise ValueError(
                f"No supported modality found in dataset features: {list(features.keys())}"
            )

        if has_video:
            # 16 evenly spaced frames, np.linspace(0, n - 1, 16).round(), as in
            # processing_mistral_contrastive.py:28. For clips with fewer than 16
            # frames the collator repeats frames in place, which picks slightly
            # different repeats than the authors' linspace.
            inputs.collate_fn = FramesCollator(num_frames=self.num_frames)

        all_embeddings = []
        with torch.inference_mode():
            for batch in tqdm(inputs, disable=not show_progress_bar, desc="Encoding"):
                # Every embedding is L2-normalized float32, whatever the weights' dtype
                embeddings = []
                if has_text:
                    embeddings.append(self._embed_texts(batch["text"]))
                if has_image:
                    embeddings.append(self._embed_images(batch["image"]))
                if has_video:
                    embeddings.append(self._embed_videos(batch["video"]))
                # The model does not encode mixed inputs jointly. For an input with
                # several modalities, the model card suggests late fusion: embed
                # each on its own and average the embeddings (README.md:274).
                all_embeddings.append(torch.stack(embeddings).mean(dim=0).cpu())
        return torch.cat(all_embeddings, dim=0).numpy()


_CLIPSTRAL_CITATION = """
@misc{tomasini_clipstral_2026,
  archiveprefix = {arXiv},
  author = {Tomasini, Umberto and Baldassarre, Federico and Menneer, Rupert and Futeral, Matthieu and Somerville Roberts, Josselin and Andr{\\'e}, Matthieu and Thimonier, Hugo and Cha, Sean and Tep, Kilian and Gottlob, Emmanuel and Hodan, Tomas and Vaze, Sagar and others},
  eprint = {2611.40240},
  primaryclass = {cs.CV},
  title = {Clipstral: Image, Video, and Multilingual Text Embedder},
  url = {https://arxiv.org/abs/2611.40240},
  year = {2026},
}
"""

mistral_multimodal_embed_1b = ModelMeta(
    loader=MistralMultimodalEmbedWrapper,
    loader_kwargs=dict(
        image_size=448,
        video_size=224,
        transform="keep_ratio",
        num_frames=16,
    ),
    name="mistralai/Mistral-Multimodal-Embed-1B",
    revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    release_date="2026-11-30",
    # The card and paper say "multilingual" without listing the training languages.
    # These are the 36 languages of XM3600, on which the authors report retrieval
    # scores (paper, Tab. 7).
    languages=[
        "ara-Arab",
        "ben-Beng",
        "ces-Latn",
        "dan-Latn",
        "deu-Latn",
        "ell-Grek",
        "eng-Latn",
        "fas-Arab",
        "fil-Latn",
        "fin-Latn",
        "fra-Latn",
        "heb-Hebr",
        "hin-Deva",
        "hrv-Latn",
        "hun-Latn",
        "ind-Latn",
        "ita-Latn",
        "jpn-Jpan",
        "kor-Hang",
        "mri-Latn",
        "nld-Latn",
        "nor-Latn",
        "pol-Latn",
        "por-Latn",
        "quz-Latn",
        "ron-Latn",
        "rus-Cyrl",
        "spa-Latn",
        "swa-Latn",
        "swe-Latn",
        "tel-Telu",
        "tha-Thai",
        "tur-Latn",
        "ukr-Cyrl",
        "vie-Latn",
        "zho-Hans",
    ],
    modalities=["text", "image", "video"],
    model_type=["dense"],
    # safetensors metadata of the model repository
    n_parameters=1_241_620_225,
    # text_vocab_size (131072) * text_dim (1792), config.json
    n_embedding_parameters=234_881_024,
    memory_usage_mb=2368,
    embed_dim=1024,
    # No fixed context limit: rotary positions, and the authors do not truncate
    max_tokens=None,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "Sentence Transformers", "safetensors"],
    reference="https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    # About 7.6B image-text pairs and 57M video clips "from different sources"
    # (paper, Sec. 3.2); the datasets are not named.
    training_datasets=None,
    citation=_CLIPSTRAL_CITATION,
    extra_requirements_groups=["image"],
)
