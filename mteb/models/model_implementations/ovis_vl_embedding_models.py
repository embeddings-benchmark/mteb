"""Ovis-VL-Embedding (https://github.com/ATH-MaaS/Ovis-VL-Embedding): Qwen3.5 based text, image and video embedders.

Loaded through Sentence Transformers with the checkpoints' stock modules, processor and chat template, as in the
model card. Queries get the task instruction as `prompt=`, documents the saved `document` prompt (README.md,
"Retrieval interface"). Zero-shot classification labels are candidates too (same section), so they get the
`document` prompt. Videos are sampled by mteb at fps 2 with at least 4 frames (video_processor.fps and
min_frames in model/processor_config.json), capped at 64 frames.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs

# Pixels of one sampled clip, the video budget of Qwen3-VL-Embedding (total_pixels of 10 frames of 768 tokens):
# https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/main/scripts/qwen3_vl_embedding.py
# The checkpoint's own limit (234,881,024) runs out of memory on a 24 GB GPU.
VIDEO_MAX_PIXELS = 2 * 10 * 768 * 32 * 32


class OvisVLEmbeddingWrapper(InstructSentenceTransformerModel):
    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        max_pixels: int | None = None,
        video_max_pixels: int | None = VIDEO_MAX_PIXELS,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, revision=revision, device=device, **kwargs)
        processing_kwargs = self.model[0].processing_kwargs
        processing_kwargs.setdefault("video", {})["do_sample_frames"] = False
        if max_pixels is not None:
            size = dict(self.model[0].processor.image_processor.size)
            processing_kwargs.setdefault("image", {})["size"] = {
                "shortest_edge": size["shortest_edge"],
                "longest_edge": max_pixels,
            }
        if video_max_pixels is not None:
            size = dict(self.model[0].processor.video_processor.size)
            processing_kwargs["video"]["size"] = {
                "shortest_edge": size["shortest_edge"],
                "longest_edge": video_max_pixels,
            }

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
        features = inputs.dataset.features  # type: ignore[attr-defined]
        if (
            prompt_type is None
            and "zeroshot" in task_metadata.type.lower()
            and not {"image", "video", "audio"} & set(features)
        ):
            prompt_type = PromptType.document
        return super().encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )


OVIS_EMBEDDING_CITATION = """@article{ovis-embeddingteam_ovis-embedding_2026,
  author = {{Ovis-Embedding Team}},
  journal = {arXiv preprint arXiv:2609.25165},
  title = {Ovis-Embedding: Pushing the Frontiers of Universal Omni-Modal Embeddings},
  url = {https://arxiv.org/abs/2609.25165},
  year = {2026},
}"""

# The MMEB-v2 instruction for visual document retrieval, which the paper evaluates with (section 5.1):
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/vidore_dataset.py#L12
MMEB_VISDOC_INSTRUCTION = "Find a document image that matches the given query:"
_OVIS_VL_PROMPTS = {
    "DocumentUnderstanding": MMEB_VISDOC_INSTRUCTION,
    "VisRAGRetArxivQA": MMEB_VISDOC_INSTRUCTION,
    "VisRAGRetChartQA": MMEB_VISDOC_INSTRUCTION,
    "VisRAGRetInfoVQA": MMEB_VISDOC_INSTRUCTION,
    "VisRAGRetMPDocVQA": MMEB_VISDOC_INSTRUCTION,
    "VisRAGRetPlotQA": MMEB_VISDOC_INSTRUCTION,
    "VisRAGRetSlideVQA": MMEB_VISDOC_INSTRUCTION,
}

OVIS_VL_TRAINING_DATASETS = {
    "Imagenet1k",
    "Imagenet1kZeroShot",
    "SUN397",
    "SUN397ZeroShot",
    "CUB200I2IRetrieval",
    "MSCOCOI2TRetrieval",
    "MSCOCOT2IRetrieval",
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VisRAGRetInfoVQA",
    "VisRAGRetMPDocVQA",
    "JinaVDRDocVQARetrieval",
    "JinaVDRInfovqaRetrieval",
}

_OVIS_VL_LOADER_KWARGS = dict(
    model_kwargs={"dtype": "bfloat16"},
    prompts_dict=_OVIS_VL_PROMPTS,
    # documents fall back to the checkpoint's default `document` prompt
    apply_instruction_to_passages=False,
    fps=2.0,
    max_frames=64,
    min_frames=4,
)

ovis_vl_embedding_2b = ModelMeta(
    loader=OvisVLEmbeddingWrapper,
    loader_kwargs=_OVIS_VL_LOADER_KWARGS,
    name="ATH-MaaS/Ovis-VL-Embedding-2B",
    model_type=["dense"],
    languages=None,
    open_weights=True,
    revision="203db62b2550f66edd194928fc43eabe8cca3add",
    release_date="2026-09-21",
    modalities=["image", "text", "video"],
    n_parameters=2_213_241_664,
    n_embedding_parameters=508_559_360,
    memory_usage_mb=4221,
    embed_dim=2048,
    license="apache-2.0",
    max_tokens=262144,
    reference="https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    adapted_from="Qwen/Qwen3.5-2B",
    public_training_code=None,
    public_training_data=None,
    training_datasets=OVIS_VL_TRAINING_DATASETS,
    citation=OVIS_EMBEDDING_CITATION,
    # transformers<5.15 carries rotary offsets from an image batch into the next text-only batch
    extra_requirements_groups=["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
)

ovis_vl_embedding_9b = ModelMeta(
    loader=OvisVLEmbeddingWrapper,
    loader_kwargs=_OVIS_VL_LOADER_KWARGS,
    name="ATH-MaaS/Ovis-VL-Embedding-9B",
    model_type=["dense"],
    languages=None,
    open_weights=True,
    revision="a632f7b881d64a3a69ac9decc7c3d9edd79ca87c",
    release_date="2026-09-21",
    modalities=["image", "text", "video"],
    n_parameters=8_392_695_024,
    n_embedding_parameters=1_017_118_720,
    memory_usage_mb=16008,
    embed_dim=4096,
    license="apache-2.0",
    max_tokens=262144,
    reference="https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-9B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    adapted_from="Qwen/Qwen3.5-9B",
    public_training_code=None,
    public_training_data=None,
    training_datasets=OVIS_VL_TRAINING_DATASETS,
    citation=OVIS_EMBEDDING_CITATION,
    extra_requirements_groups=["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
)
