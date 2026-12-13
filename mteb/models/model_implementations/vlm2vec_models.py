from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb._requires_package import (
    suggest_package,
)
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import FramesCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs

logger = logging.getLogger(__name__)

VLM2VEC_CITATION = """@inproceedings{jiang_vlm2vec_2025,
  archiveprefix = {arXiv},
  author = {Ziyan Jiang and Rui Meng and Xinyi Yang and Semih Yavuz and Yingbo Zhou and Wenhu Chen},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2410.05160},
  title = {{VLM}2Vec: Training Vision-Language Models for Massive Multimodal Embedding Tasks},
  url = {https://openreview.net/forum?id=TE0KOzWYAF},
  year = {2025},
}"""


class VLM2VecWrapper(AbsEncoder):
    """Adapted from https://github.com/TIGER-AI-Lab/VLM2Vec/blob/main/src/model/model.py"""

    def __init__(
        self,
        model_name: str = "TIGER-Lab/VLM2Vec-LoRA",
        device: str | None = None,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if suggest_package(
            self,
            "flash_attn",
            model_name,
            "pip install flash-attn --no-build-isolation",
        ):
            pass

        from peft import LoraConfig, PeftModel
        from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

        self.pooling = "last"
        self.normalize = True
        self.temperature = 1.0
        self.hidden_size = 4096
        self.device = device

        # Loading the base model
        base_model_name = "microsoft/Phi-3.5-vision-instruct"
        config = AutoConfig.from_pretrained(base_model_name, trust_remote_code=True)
        config.use_cache = False
        config.padding_side = "right"

        checkpoint_path = model_name if model_name else base_model_name
        base_model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            config=config,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        base_model.padding_side = "right"

        # Building the model on top of the base
        if "LoRA" in model_name:
            lora_config = LoraConfig.from_pretrained(checkpoint_path)
            lora_model = PeftModel.from_pretrained(
                base_model, checkpoint_path, config=lora_config
            )
            merged_model = lora_model.merge_and_unload()
            model = merged_model.to(torch.bfloat16)  # propagate dtype.
        else:
            model = base_model.to(torch.bfloat16)

        model.eval()
        model.to(device)
        self.mdl = model

        self.processor = AutoProcessor.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            num_crops=4,
        )

    def encode_input(self, inputs: dict[str, Any]) -> torch.Tensor:
        hidden_states = self.mdl(**inputs, return_dict=True, output_hidden_states=True)
        hidden_states = hidden_states.hidden_states[-1]
        pooled_output = self._pooling(hidden_states, inputs["attention_mask"])
        return pooled_output

    def _pooling(
        self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        import torch

        if self.pooling == "last":
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_state.shape[0]
            reps = last_hidden_state[
                torch.arange(batch_size, device=last_hidden_state.device),
                sequence_lengths,
            ]
        else:
            raise NotImplementedError
        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps

    # reference: https://github.com/TIGER-AI-Lab/VLM2Vec/blob/main/src/data/collator/eval_collator.py
    def get_image_embeddings(
        self,
        images: DataLoader[BatchedInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        text = "<|image_1|> Represent the given image."
        all_image_embeddings = []

        with torch.no_grad():
            for batch in tqdm(
                images, disable=not show_progress_bar, desc="Image Encoding"
            ):
                input_ids, pixel_values, image_sizes = [], [], []
                for b in batch["image"]:
                    inputs = self.processor(
                        text,
                        b,
                        return_tensors="pt",
                        max_length=256,
                        truncation=True,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    input_ids.append(inputs["input_ids"].squeeze(0).unsqueeze(1))
                    pixel_values.append(inputs["pixel_values"])
                    image_sizes.append(inputs["image_sizes"])

                input_ids = torch._C._nn.pad_sequence(
                    input_ids,
                    batch_first=True,
                    padding_value=self.processor.tokenizer.pad_token_id,
                ).squeeze(2)
                attention_mask = input_ids.ne(self.processor.tokenizer.pad_token_id)

                pixel_values = torch.cat(pixel_values, dim=0)
                image_sizes = torch.cat(image_sizes, dim=0)
                inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "pixel_values": pixel_values,
                    "image_sizes": image_sizes,
                }

                image_outputs = self.encode_input(inputs)
                all_image_embeddings.append(image_outputs.cpu().to(torch.float32))

        all_image_embeddings = torch.cat(all_image_embeddings, dim=0)
        return all_image_embeddings

    def get_text_embeddings(
        self,
        texts: DataLoader[BatchedInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        all_text_embeddings = []

        with torch.no_grad():
            for batch in tqdm(
                texts, disable=not show_progress_bar, desc="Text Encoding"
            ):
                input_ids = []
                for text in batch["text"]:
                    inputs = self.processor(
                        text,
                        None,
                        return_tensors="pt",
                        max_length=256,
                        truncation=True,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    input_ids.append(inputs["input_ids"].squeeze(0).unsqueeze(1))

                input_ids = torch._C._nn.pad_sequence(
                    input_ids,
                    batch_first=True,
                    padding_value=self.processor.tokenizer.pad_token_id,
                ).squeeze(2)
                attention_mask = input_ids.ne(self.processor.tokenizer.pad_token_id)
                inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }

                text_outputs = self.encode_input(inputs)
                all_text_embeddings.append(text_outputs.cpu().to(torch.float32))

        all_text_embeddings = torch.cat(all_text_embeddings, dim=0)
        return all_text_embeddings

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
        import torch

        if "text" in inputs.dataset.features and "image" in inputs.dataset.features:
            all_fused_embeddings = []

            with torch.no_grad():
                for batch in inputs:
                    input_ids, pixel_values, image_sizes = [], [], []
                    batch_text = batch["text"]
                    batch_image = batch["image"]
                    for item_image, item_text in zip(
                        batch_image, batch_text, strict=True
                    ):
                        inputs = self.processor(
                            f"<|image_1|> Represent the given image with the following question: {item_text}",
                            item_image,
                            return_tensors="pt",
                            max_length=256,
                            truncation=True,
                        )
                        inputs = {k: v.to(self.device) for k, v in inputs.items()}
                        input_ids.append(inputs["input_ids"].squeeze(0).unsqueeze(1))
                        pixel_values.append(inputs["pixel_values"])
                        image_sizes.append(inputs["image_sizes"])

                    input_ids = torch._C._nn.pad_sequence(
                        input_ids,
                        batch_first=True,
                        padding_value=self.processor.tokenizer.pad_token_id,
                    ).squeeze(2)
                    attention_mask = input_ids.ne(self.processor.tokenizer.pad_token_id)

                    pixel_values = torch.cat(pixel_values, dim=0)
                    image_sizes = torch.cat(image_sizes, dim=0)
                    inputs = {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "pixel_values": pixel_values,
                        "image_sizes": image_sizes,
                    }

                    outputs = self.encode_input(inputs)
                    all_fused_embeddings.append(outputs.cpu().to(torch.float32))

                fused_embeddings = torch.cat(all_fused_embeddings, dim=0)
                return fused_embeddings
        elif "image" in inputs.dataset.features:
            image_embeddings = self.get_image_embeddings(inputs, **kwargs)
            return image_embeddings
        elif "text" in inputs.dataset.features:
            text_embeddings = self.get_text_embeddings(inputs, **kwargs)
            return text_embeddings
        raise ValueError


_VLM2VEC2_VIDEO_TOKEN = "<|video_pad|>"  # noqa: S105
_VLM2VEC2_IMAGE_TOKEN = "<|image_pad|>"  # noqa: S105

# MMEB-V2's instruction for the video side of video classification
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/d00b5dcdeaa099f9ddb221ea081128d609c22acb/src/data/eval_dataset/video_classification_utils.py
_VLM2VEC2_VIDEO_CLS_INSTRUCTIONS: dict[str, str] = {
    "Kinetics700VZeroShot": "Recognize the category of the video content.",
    "SomethingSomethingV2Classification": "What actions or object interactions are being performed by the person in the video?",
    "UCF101VideoZeroShotClassification": "What activities or sports are being performed by the person in the video?",
    "HMDB51ZeroShot": "What actions or objects interactions are the person in the video doing?",
    "BreakfastZeroShot": "Recognize the breakfast type that the person is cooking in the video.",
}

_VLM2VEC2_TASK_PROMPTS: dict[str, dict[str, str]] = {
    # --- Video retrieval ---
    "DiDeMoT2VRetrieval": {
        "query": "Find a video that includes the following described scenes:",
        "document": "Understand the content of the provided video.",
    },
    "DiDeMoV2TRetrieval": {
        "query": "Understand the content of the provided video.",
        "document": "Find a video that includes the following described scenes:",
    },
    "MSRVTTT2V": {
        "query": "Find a video that contains the following visual content:",
        "document": "Understand the content of the provided video.",
    },
    "MSRVTTV2T": {
        "query": "Understand the content of the provided video.",
        "document": "Find a video that contains the following visual content:",
    },
    "MSVDT2VRetrieval": {
        "query": "Find the video snippet that corresponds to the given summary:",
        "document": "Understand the content of the provided video.",
    },
    "MSVDV2TRetrieval": {
        "query": "Understand the content of the provided video.",
        "document": "Find the video snippet that corresponds to the given summary:",
    },
    "VATEXT2VRetrieval": {
        "query": "Select a video that fits the description provided:",
        "document": "Understand the content of the provided video.",
    },
    "VATEXV2TRetrieval": {
        "query": "Understand the content of the provided video.",
        "document": "Select a video that fits the description provided:",
    },
    "YouCook2T2VRetrieval": {
        "query": "Find a video that demonstrates the following action while making a recipe:",
        "document": "Understand the content of the provided video.",
    },
    "YouCook2V2TRetrieval": {
        "query": "Understand the content of the provided video.",
        "document": "Find a video that demonstrates the following action while making a recipe:",
    },
    # --- Composed video retrieval (OmniCVR) ---
    # MMEB has no composed *video* task; the query adapts MMEB's composed image
    # retrieval (CIRR) instruction, "Given an image, find a similar everyday
    # image with the described changes:", to video, and the document side uses
    # the MMEB-V2 video-corpus instruction.
    **{
        name: {
            "query": "Given a video, find a similar video with the described changes:",
            "document": "Understand the content of the provided video.",
        }
        for name in (
            "OmniCVRVT2VRetrieval",
            "OmniCVRMiniVT2VRetrieval",
            "OmniCVRMiniVT2VRetrievalHardNegatives",
        )
    },
    # --- Image retrieval (VisRAG) ---
    "VisRAGRetChartQA": {
        "query": "Find a document image that matches the given query:",
        "document": "Understand the content of the provided document image.",
    },
    "VisRAGRetInfoVQA": {
        "query": "Find a document image that matches the given query:",
        "document": "Understand the content of the provided document image.",
    },
    "VisRAGRetMPDocVQA": {
        "query": "Find a document image that matches the given query:",
        "document": "Understand the content of the provided document image.",
    },
    "VisRAGRetArxivQA": {
        "query": "Find a document image that matches the given query:",
        "document": "Understand the content of the provided document image.",
    },
    "VisRAGRetPlotQA": {
        "query": "Find a document image that matches the given query:",
        "document": "Understand the content of the provided document image.",
    },
    "VisRAGRetSlideVQA": {
        "query": "Find a document image that matches the given query:",
        "document": "Understand the content of the provided document image.",
    },
    # --- Image retrieval (Vidore) ---
    **{
        name: {
            "query": "Find a document image that matches the given query:",
            "document": "Understand the content of the provided document image.",
        }
        for name in (
            "VidoreArxivQARetrieval",
            "VidoreDocVQARetrieval",
            "VidoreInfoVQARetrieval",
            "VidoreTabfquadRetrieval",
            "VidoreTatdqaRetrieval",
            "VidoreShiftProjectRetrieval",
            "VidoreSyntheticDocQAAIRetrieval",
            "VidoreSyntheticDocQAEnergyRetrieval",
            "VidoreSyntheticDocQAGovernmentReportsRetrieval",
            "VidoreSyntheticDocQAHealthcareIndustryRetrieval",
            "Vidore2ESGReportsRetrieval",
            "Vidore2EconomicsReportsRetrieval",
            "Vidore2BioMedicalLecturesRetrieval",
            "Vidore2ESGReportsHLRetrieval",
            "Vidore3FinanceEnRetrieval",
            "Vidore3FinanceEnRetrieval.v2",
            "Vidore3FinanceFrRetrieval",
            "Vidore3FinanceFrRetrieval.v2",
            "Vidore3IndustrialRetrieval",
            "Vidore3IndustrialRetrieval.v2",
            "Vidore3PharmaceuticalsRetrieval",
            "Vidore3PharmaceuticalsRetrieval.v2",
            "Vidore3ComputerScienceRetrieval",
            "Vidore3ComputerScienceRetrieval.v2",
            "Vidore3HrRetrieval",
            "Vidore3HrRetrieval.v2",
            "Vidore3EnergyRetrieval",
            "Vidore3EnergyRetrieval.v2",
            "Vidore3PhysicsRetrieval",
            "Vidore3PhysicsRetrieval.v2",
            "Vidore3NuclearRetrieval",
            "Vidore3NuclearRetrieval.v2",
            "Vidore3TelecomRetrieval",
            "Vidore3TelecomRetrieval.v2",
            "KoVidore2CybersecurityRetrieval",
            "KoVidore2EconomicRetrieval",
            "KoVidore2EnergyRetrieval",
            "KoVidore2HrRetrieval",
        )
    },
}


class VLM2VEC2Wrapper(AbsEncoder):
    def __init__(
        self,
        model: str,
        revision: str | None = None,
        *,
        device: str | None = None,
        # 8 frames, evenly spaced: num_frames=8 on every video task in the
        # official eval config
        # https://github.com/TIGER-AI-Lab/VLM2Vec/blob/main/experiments/public/eval/video.yaml
        fps: float | None = None,
        max_frames: int | None = None,
        num_frames: int | None = 8,
        **kwargs: Any,
    ) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.fps = fps
        self.max_frames = max_frames
        self.num_frames = num_frames

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        base_model_name = "Qwen/Qwen2-VL-2B-Instruct"
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.processor.padding_side = "left"
        # images keep the checkpoint's max_pixels=1003520, as in the official eval

        torch_dtype = kwargs.pop("torch_dtype", torch.bfloat16)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model_name, torch_dtype=torch_dtype, **kwargs
        )
        self.model = PeftModel.from_pretrained(base_model, model, revision=revision)
        self.model = self.model.merge_and_unload()
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _pooling(
        last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        import torch

        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        batch_size = last_hidden_state.shape[0]
        if left_padding:
            reps = last_hidden_state[torch.arange(batch_size), -1, :]
        else:
            eos_indices = attention_mask.sum(dim=1) - 1
            reps = last_hidden_state[
                torch.arange(batch_size, device=last_hidden_state.device), eos_indices
            ]
        return torch.nn.functional.normalize(reps, p=2, dim=-1)

    def encode(  # noqa: PLR0914
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        import torch

        with torch.inference_mode():
            features = inputs.dataset.features
            has_text = "text" in features
            has_image = "image" in features
            has_video = "video" in features

            if has_video:
                inputs.collate_fn = FramesCollator(
                    num_frames=self.num_frames,
                    fps=self.fps,
                    max_frames=self.max_frames,
                )

            show_progress_bar = kwargs.get("show_progress_bar", True)

            task_prompts = _VLM2VEC2_TASK_PROMPTS.get(task_metadata.name, {})
            prompt_key = "query" if prompt_type == PromptType.query else "document"
            instruction = task_prompts.get(prompt_key, "")
            if has_video and task_metadata.name in _VLM2VEC2_VIDEO_CLS_INSTRUCTIONS:
                # classification passes no prompt_type; the video side gets the
                # dataset instruction, the labels none
                instruction = _VLM2VEC2_VIDEO_CLS_INSTRUCTIONS[task_metadata.name]

            prefix_tokens: list[str] = []
            if has_image:
                prefix_tokens.append(_VLM2VEC2_IMAGE_TOKEN)
            if has_video:
                prefix_tokens.append(_VLM2VEC2_VIDEO_TOKEN)
            prefix = " ".join(prefix_tokens)

            all_embeddings: list[torch.Tensor] = []

            for batch in tqdm(inputs, disable=not show_progress_bar, desc="Encoding"):
                batch_size = len(next(iter(batch.values())))

                prompts: list[str] = []
                batch_images: list | None = [] if has_image else None
                batch_videos: list | None = [] if has_video else None

                for i in range(batch_size):
                    text = batch["text"][i] if has_text else None
                    prompt = (
                        f"{prefix} {instruction} {text}".strip()
                        if text
                        else f"{prefix} {instruction}".strip()
                    )
                    prompts.append(prompt)
                    if has_image:
                        batch_images.append(batch["image"][i])
                    if has_video:
                        batch_videos.append(batch["video"][i])

                proc_inputs = self.processor(
                    text=prompts,
                    images=batch_images,
                    videos=batch_videos,
                    padding=True,
                    return_tensors="pt",
                )
                proc_inputs = {k: v.to(self.device) for k, v in proc_inputs.items()}

                output = self.model(
                    **proc_inputs, return_dict=True, output_hidden_states=True
                )
                hidden_states = output.hidden_states[-1]
                embs = self._pooling(hidden_states, proc_inputs["attention_mask"])
                all_embeddings.append(embs.cpu().to(torch.float32))

            return torch.cat(all_embeddings, dim=0)


vlm2vec_training_datasets = set(
    # MMEB-train
)

vlm2vec2_training_datasets = set(
    # MMEBv2-train
)

vlm2vec_lora = ModelMeta(
    loader=VLM2VecWrapper,
    name="TIGER-Lab/VLM2Vec-LoRA",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="7403b6327958071c1e33c822c7453adadccc7298",
    release_date="2024-10-08",
    modalities=["image", "text"],
    n_parameters=4161891328,
    n_embedding_parameters=98500608,
    memory_usage_mb=None,
    max_tokens=131072,
    embed_dim=3072,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/TIGER-AI-Lab/VLM2Vec",
    public_training_data="https://huggingface.co/datasets/TIGER-Lab/MMEB-train",
    framework=["PyTorch", "Transformers"],
    reference="https://huggingface.co/TIGER-Lab/VLM2Vec-LoRA",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=vlm2vec_training_datasets,
    citation=VLM2VEC_CITATION,
    extra_requirements_groups=["peft"],
)

vlm2vec_full = ModelMeta(
    loader=VLM2VecWrapper,
    name="TIGER-Lab/VLM2Vec-Full",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="e9afa98002097ac2471827ba23ea1f2ddd229480",
    release_date="2024-10-08",
    modalities=["image", "text"],
    n_parameters=4146621440,
    n_embedding_parameters=98500608,
    memory_usage_mb=7909,
    max_tokens=131072,
    embed_dim=3072,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/TIGER-AI-Lab/VLM2Vec",
    public_training_data="https://huggingface.co/TIGER-Lab/VLM2Vec-Full",
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/TIGER-Lab/VLM2Vec-Full",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=vlm2vec_training_datasets,
    citation=VLM2VEC_CITATION,
    extra_requirements_groups=["peft"],
)

vlm2vec2 = ModelMeta(
    loader=VLM2VEC2Wrapper,
    name="VLM2Vec/VLM2Vec-V2.0",
    revision="e39ff079b8275ef876d3656da8c0bddbff3c4dde",
    release_date="2025-04-30",
    languages=["eng-Latn"],
    n_parameters=2208985600,
    n_embedding_parameters=233_373_696,
    memory_usage_mb=4213,
    max_tokens=32768,
    embed_dim=1536,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Transformers", "safetensors"],
    reference="https://huggingface.co/VLM2Vec/VLM2Vec-V2.0",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=None,
    training_datasets=vlm2vec_training_datasets | vlm2vec2_training_datasets,
    adapted_from="Qwen/Qwen2-VL-2B-Instruct",
    superseded_by=None,
    modalities=["text", "image", "video"],
    model_type=["dense"],
    citation="""
@article{meng_vlm2vec-v2_2026,
  archiveprefix = {arXiv},
  author = {Rui Meng and Ziyan Jiang and Ye Liu and Mingyi Su and Xinyi Yang and Yuepeng Fu and Can Qin and Raghuveer Thirukovalluru and Xuan Zhang and Zeyuan Chen and Ran Xu and Caiming Xiong and Yingbo Zhou and Wenhu Chen and Semih Yavuz},
  eprint = {2507.04590},
  issn = {2835-8856},
  journal = {Transactions on Machine Learning Research},
  note = {},
  title = {{VLM}2Vec-V2: Advancing Multimodal Embedding for Videos, Images, and Visual Documents},
  url = {https://openreview.net/forum?id=TpU38jbKIJ},
  year = {2026},
}""",
    contacts=None,
    extra_requirements_groups=["peft", "transformers-v4"],
)
