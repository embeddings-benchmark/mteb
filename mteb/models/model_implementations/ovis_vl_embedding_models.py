"""Ovis-VL-Embedding (https://github.com/ATH-MaaS/Ovis-VL-Embedding): Qwen3.5 based text, image and video embedders.

The checkpoints are Sentence Transformers models (Transformer, last-token Pooling, Normalize) and are loaded
with their stock modules, processor and chat template. The instruction is rendered as the system turn and the
input as the user turn, which is what `SentenceTransformer.encode(..., prompt=...)` does for these checkpoints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    from mteb.abstasks.task_metadata import TaskMetadata

# The saved `query` and `document` prompts, and the default of `encode()`
# https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/blob/203db62b2550f66edd194928fc43eabe8cca3add/config_sentence_transformers.json
DEFAULT_INSTRUCTION = "Represent the user's input."
# An mteb cap on the pixels of one sampled clip (frames x height x width), about 7,680 visual tokens. It is the
# budget Qwen3-VL-Embedding is evaluated with (total_pixels of 10 frames of 768 tokens, per pair of frames):
# https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/main/scripts/qwen3_vl_embedding.py
# The checkpoint's own limit is 234,881,024, which is about 28,000 tokens for 64 frames of 720p video.
VIDEO_MAX_PIXELS = 2 * 10 * 768 * 32 * 32


class OvisVLEmbeddingWrapper(InstructSentenceTransformerModel):
    """Sentence Transformers with the checkpoint's stock modules; sets the instructions and the video sampling."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        # fps=2 and min_frames=4: video_processor.fps and video_processor.min_frames
        # https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/blob/203db62b2550f66edd194928fc43eabe8cca3add/model/processor_config.json
        fps: float | None = 2.0,
        # 64 is an mteb cap; the checkpoint's video config allows max_frames=768
        max_frames: int | None = 64,
        num_frames: int | None = None,
        # None keeps the checkpoint's image limit of 16,777,216 pixels (16,384 visual tokens)
        max_pixels: int | None = None,
        video_max_pixels: int | None = VIDEO_MAX_PIXELS,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name,
            revision=revision,
            device=device,
            fps=fps,
            max_frames=max_frames,
            num_frames=num_frames,
            min_frames=4,
            **kwargs,
        )
        # VideoCollator has sampled the frames already, so the processor must not sample them again.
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

    def get_task_instruction(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str:
        # "Pair the query with the task instruction"; candidates keep the saved `document` prompt
        # https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/blob/203db62b2550f66edd194928fc43eabe8cca3add/README.md#retrieval-interface
        if prompt_type == PromptType.document:
            return DEFAULT_INSTRUCTION
        instruction = super().get_task_instruction(task_metadata, prompt_type)
        return instruction.strip() or DEFAULT_INSTRUCTION


OVIS_EMBEDDING_CITATION = """@article{ovisembedding2026,
  author = {{Ovis-Embedding Team}},
  journal = {arXiv preprint arXiv:2609.25165},
  title = {Ovis-Embedding: Pushing the Frontiers of Universal Omni-Modal Embeddings},
  url = {https://arxiv.org/abs/2609.25165},
  year = {2026},
}"""

# The authors evaluate on MMEB-v2 with "the task instruction defined by the corresponding benchmark"
# (section 5.1 of the paper). For the visual document tasks that is one instruction:
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/main/src/data/eval_dataset/vidore_dataset.py#L12
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/main/src/data/eval_dataset/visrag_dataset.py#L13
# The model is sensitive to it: with mteb's own prompt for these tasks the 2B model scores 4 to 8 points of
# nDCG@5 below the authors on five ViDoRe v1 tasks, with this instruction it is within about 2 on each.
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

_OVIS_VL_LOADER_KWARGS = dict(
    # The weights are stored in bfloat16 (`dtype` in model/config.json)
    model_kwargs={"torch_dtype": OutputDType.BF16},
    prompts_dict=_OVIS_VL_PROMPTS,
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
    training_datasets=None,
    citation=OVIS_EMBEDDING_CITATION,
    extra_requirements_groups=["openembed"],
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
    training_datasets=None,
    citation=OVIS_EMBEDDING_CITATION,
    extra_requirements_groups=["openembed"],
)
