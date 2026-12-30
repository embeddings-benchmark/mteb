from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from mteb._log_once import LogOnce
from mteb.models.modality_collators import FramesCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    MultiVectorWrapper,
    _concatenate_ragged_batches,
    _encode_batches,
    _select_encode_function,
)
from mteb.types import OutputDType, PromptType

from .colqwen_models import ColQwen3_5Wrapper

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs

logger = logging.getLogger(__name__)


def _enable_bidirectional_attention(model: Any) -> None:  # noqa: ANN401
    """Encoder-ize the full-attention layers of a ColQwen3.5 backbone.

    Mirrors `ColQwen3_5.enable_bidirectional_attention` from the EVIE release:
    https://github.com/Tencent/EVIE/blob/main/colpali/colpali_engine/models/qwen3_5/colqwen3_5/modeling_colqwen3_5.py#L20

    Two switches have to be flipped, and they are not interchangeable:

    * `config.is_causal=False` is what `create_causal_mask` reads to build a
      bidirectional mask instead of a causal one. Whenever a batch is padded
      the mask tensor is what sdpa actually honours, so without this the
      attention silently stays causal.
    * `Qwen3_5Attention.is_causal=False` is what flash_attention_2 reads, since
      FA2 only receives the 2D padding mask.

    Qwen3.5 interleaves GatedDeltaNet (`linear_attention`) and dense
    (`full_attention`) layers; only the dense ones are touched.
    """
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None:
            cfg.is_causal = False

    text_model = model.language_model
    layer_types = text_model.config.layer_types
    for layer, layer_type in zip(text_model.layers, layer_types, strict=True):
        if layer_type == "full_attention":
            layer.self_attn.is_causal = False


class EvieWrapper(ColQwen3_5Wrapper):
    """EVIE: ColQwen3.5 with the full-attention layers encoder-ized.

    colpali_engine builds ColQwen3_5 causal. EVIE was trained and released with
    bidirectional attention over the full-attention layers (the linear/recurrent
    layers are left alone), so the flag has to be flipped after loading or the
    embeddings are not the ones the checkpoint was trained to produce.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        max_num_visual_tokens: int = 1024,
        attn_implementation: str = "flash_attention_2",
        **kwargs: Any,
    ):
        from transformers.utils.import_utils import is_flash_attn_2_available

        # EVIE's reported numbers come from flash_attention_2, and the choice is
        # not free: under bf16 the reduction order differs enough from sdpa to
        # move a ViDoRe v3 domain by ~0.15 nDCG@10. Prefer FA2 when it is
        # available, but fall back to sdpa so the model still runs without it.
        if (
            attn_implementation == "flash_attention_2"
            and not is_flash_attn_2_available()
        ):
            logger.warning(
                "flash_attention_2 is not available; falling back to "
                "attn_implementation='sdpa'. EVIE's reported nDCG@10 uses "
                "flash_attention_2, and sdpa can shift it by roughly 0.15 per "
                "domain. Install it with `pip install flash-attn` to reproduce "
                "the reported numbers exactly."
            )
            attn_implementation = "sdpa"
        kwargs["attn_implementation"] = attn_implementation

        super().__init__(
            model_name=model_name, revision=revision, device=device, **kwargs
        )

        _enable_bidirectional_attention(self.model)

        # The released page budget is 16384 visual tokens; reported results use 1024.
        from colpali_engine.models import ColQwen3_5Processor

        self.processor = ColQwen3_5Processor.from_pretrained(
            model_name,
            revision=revision,
            max_num_visual_tokens=max_num_visual_tokens,
        )


def _omnievie_query_prompt(
    task_metadata: TaskMetadata, media: str | None, query_video_prompt: str
) -> str | None:
    """The instruction of a task's queries, chosen as the release's `encode_query` does.

    An instruction given by the caller replaces the default one, and the authors' MMEB
    evaluation passes each benchmark's own query instruction, so the task's query prompt
    comes first. Without one, a text query for videos takes the saved `query_video` prompt,
    and an image or video query keeps the default that the chat template picks.
    https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/encoder.py#L191-L206
    https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/scripts/reproduce_mmeb.py#L38-L44
    """
    instruction = task_metadata.prompt
    if isinstance(instruction, dict):
        instruction = instruction.get(PromptType.query.value)
    if instruction and instruction.strip():
        return instruction.strip()
    if media is None and "video" in task_metadata.get_modalities(PromptType.document):
        return query_video_prompt
    return None


class _OneFpsFramesCollator(FramesCollator):
    """`FramesCollator` whose clips are numbered at one frame per second, whatever the source timing.

    Frames are sampled exactly as `FramesCollator` samples them; each clip is then given
    metadata under which its n sampled frames read as frames 0..n-1 of an n-second video
    at 1 fps.

    This matters because Qwen3-VL turns the metadata into text: the processor puts a
    timestamp (`index / fps`, averaged over each frame pair) in front of every temporal
    group of video tokens. The release builds the metadata this way for every clip, in
    training and at inference, so the model has only seen these timestamps:
    https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/processing.py#L80-L97
    With the source timing that `FramesCollator` records, the prompt would differ. For
    32 frames of a 10-second, 30 fps clip, the source timing gives timestamps 0.2, 0.8,
    1.5, ... 9.8 seconds, while the release gives 0.5, 2.5, 4.5, ... 30.5.

    `FramesCollator(fps=1)` does not do the same: its `fps` sets how many frames are
    sampled, not how they are numbered, so the metadata still holds the source frame
    rate and indices. It also can't be combined with `num_frames`, which this wrapper
    needs for the paper's 32-frame setting.
    """

    def __call__(self, inputs: list[dict[str, Any]]) -> BatchedInput:
        batch = super().__call__(inputs)
        # The pre-sampled video input of sentence-transformers, which keeps this metadata
        # with its clip; the collator's own `video_metadata` column is left unused.
        batch["video"] = [
            {
                "array": frames,
                "video_metadata": {
                    "fps": 1.0,
                    "total_num_frames": len(frames),
                    "frames_indices": list(range(len(frames))),
                    "duration": float(len(frames)),
                },
            }
            for frames in batch["video"]
        ]
        return batch


class OmniEvieWrapper(MultiVectorWrapper):
    """OmniEVIE in its uncompressed ("Full") mode, loaded as a sentence-transformers `MultiVectorEncoder`.

    The generic `MultiVectorWrapper` is extended with what the release does: the task's
    query instruction (or the `query_video` prompt) and 32 frames per clip numbered at one
    per second. The compressed index of the `omnievie` package (ST-HAC pooling and the
    query gate) is not part of this wrapper.

    Documents are encoded with all their modalities. The chat template refuses an image or
    video document that also has text, so tasks whose documents carry both (the OCR pages
    of ViDoRe v3, or OVEN and WebQA) need `drop_document_text=True`, which encodes such
    documents from their image or video alone, as the authors' MMEB evaluation does:
    https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/scripts/reproduce_mmeb.py#L57

    Unlike the release and the model card, inputs are batched: since transformers zeroes
    padded positions before the linear-attention layers, left padding no longer changes
    the embeddings beyond floating-point noise.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        embed_dim: int | None = None,
        num_frames: int = 32,
        drop_document_text: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            model_name,
            revision=revision,
            device=device,
            num_frames=num_frames,
            truncate_dim=embed_dim,
            **kwargs,
        )
        self.drop_document_text = drop_document_text
        backbone = self.model[0].auto_model
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/backbone.py#L33-L41
        _enable_bidirectional_attention(backbone)

        def reset_rope_deltas(module: Any, args: Any, kwargs: Any) -> None:  # noqa: ANN401
            # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/encoder.py#L82-L83
            module.rope_deltas = None

        if hasattr(backbone, "rope_deltas"):
            backbone.register_forward_pre_hook(reset_rope_deltas, with_kwargs=True)

    def _encode(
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
        media = next((m for m in ("video", "image") if m in features), None)
        if media is None and "text" not in features:
            raise ValueError(
                f"OmniEVIE encodes text, images and video, but task '{task_metadata.name}' "
                f"provides {list(features)}."
            )
        if media == "video":
            # The release's video processor caps 32 frames below its own 14,400-token
            # budget, so the frames need no resizing here.
            inputs.collate_fn = _OneFpsFramesCollator(num_frames=self.num_frames)

        is_query = prompt_type == PromptType.query
        prompt = None
        if is_query:
            prompt = _omnievie_query_prompt(
                task_metadata, media, self.model.prompts["query_video"]
            )
        LogOnce(logger).info(
            f"OmniEVIE: task={task_metadata.name} {prompt_type=} uses {prompt=}"
        )
        # Token embeddings are always returned in float16
        kwargs.pop("precision", None)
        return _encode_batches(
            inputs,
            is_multimodal=media is not None,
            encode_function=_select_encode_function(self.model, prompt_type),
            prompt=prompt,
            # An empty text renders as no text
            modalities=(
                [media]
                if media and self.drop_document_text and not is_query
                else ["image", "text", "video"]
            ),
            postprocess_batch=lambda vectors: [
                vector.half().cpu() for vector in vectors
            ],
            concatenate_batches=_concatenate_ragged_batches,
            encode_text_per_batch=True,
            **kwargs,
        )


EVIE_TRAINING_DATA = {
    # from https://huggingface.co/datasets/vidore/colpali_train_set
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreArxivQARetrieval",
    # from https://huggingface.co/datasets/openbmb/VisRAG-Ret-Train-Synthetic-data
    "VisRAG-Ret-Train-Synthetic-data",
    # from https://huggingface.co/datasets/openbmb/VisRAG-Ret-Train-In-domain-data
    "VisRAG-Ret-Train-In-domain-data",
    # from https://huggingface.co/datasets/llamaindex/vdr-multilingual-train
    "VDRMultilingualRetrieval",
    # from https://huggingface.co/datasets/Metric-AI/tabfquad_train_set
    "VidoreTabfquadRetrieval",
}

_EVIE_LANGUAGES = [
    "eng-Latn",
    "fra-Latn",
    "deu-Latn",
    "spa-Latn",
    "ita-Latn",
    "por-Latn",
]

_CITATION = """
@misc{wang_evie_2026,
    title={EVIE: Evidence-Vector-Informed Embeddings for Visual Document Retrieval},
    author={Zifei Wang and Wei Wen and Qiang Ji and Qian-Wen Zhang and Ruizhi Qiao and Xing Sun},
    year={2026},
    eprint={2610.11553},
    archivePrefix={arXiv},
    primaryClass={cs.IR},
    url={https://arxiv.org/abs/2610.11553},
}"""

evie_8b = ModelMeta(
    loader=EvieWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.BF16,
    ),
    name="tencent/EVIE-8B",
    model_type=["late-interaction"],
    languages=_EVIE_LANGUAGES,
    revision="b3cbfc6cf6bf18fe7da480eacb0f70017d666fe9",
    release_date="2026-09-04",
    modalities=["image", "text"],
    n_parameters=8_409_476_336,
    n_embedding_parameters=1_017_118_720,  # vocab 248320 x hidden 4096
    memory_usage_mb=16819,
    max_tokens=262144,
    embed_dim=4096,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/Tencent/EVIE",
    public_training_data=None,
    framework=["PyTorch", "ColPali", "Sentence Transformers", "safetensors"],
    reference="https://huggingface.co/tencent/EVIE-8B",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=False,
    training_datasets=EVIE_TRAINING_DATA,
    # colpali_engine needs torch<2.14, which has no Python 3.15 wheels
    extra_requirements_groups=[
        "colpali_engine>=0.3.18; python_version < '3.15'",
        "torchvision>=0.22.1",
        "transformers>=5.13.1,<6.0.0",
    ],
    citation=_CITATION,
)

evie_4_5b = ModelMeta(
    loader=EvieWrapper,
    loader_kwargs=dict(
        torch_dtype=OutputDType.BF16,
    ),
    name="tencent/EVIE-4.5B",
    model_type=["late-interaction"],
    languages=_EVIE_LANGUAGES,
    revision="8aecfa955e5e7d56a251291942f6f0717badb238",
    release_date="2026-09-04",
    modalities=["image", "text"],
    n_parameters=4_544_510_464,
    n_embedding_parameters=635_699_200,  # vocab 248320 x hidden 2560, tied
    memory_usage_mb=9089,
    max_tokens=262144,
    # Prefix-MRL: one Linear(2560, 2048) whose leading slices are valid
    # truncations. Results are reported at the full 2048 width.
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/Tencent/EVIE",
    public_training_data=None,
    framework=["PyTorch", "ColPali", "Sentence Transformers", "safetensors"],
    reference="https://huggingface.co/tencent/EVIE-4.5B",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=False,
    training_datasets=EVIE_TRAINING_DATA,
    extra_requirements_groups=[
        "colpali_engine>=0.3.18; python_version < '3.15'",
        "torchvision>=0.22.1",
        "transformers>=5.13.1,<6.0.0",
    ],
    citation=_CITATION,
)

_OMNIEVIE_CITATION = """
@article{wang_omnievie_2026,
    title={OmniEVIE: Evidence-Vector-Informed Embedding for Multi-modal Retrieval},
    author={Wang, Zifei and Wen, Wei and Ji, Qiang and Zhang, Qian-Wen and Qiao, Ruizhi and Liu, He and Sun, Xing and Lin, Qiang},
    journal={arXiv preprint arXiv:2611.32203},
    year={2026},
    eprint={2611.32203},
    archivePrefix={arXiv},
    url={https://arxiv.org/abs/2611.32203},
}"""

omnievie_4b = ModelMeta(
    loader=OmniEvieWrapper,
    loader_kwargs=dict(
        # The release runs flash_attention_2; under bf16, sdpa gives slightly different
        # embeddings. Without flash-attn, pass model_kwargs={"attn_implementation": "sdpa"}.
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/encoder.py#L69-L71
        model_kwargs={"attn_implementation": "flash_attention_2"},
        # 32 frames per clip, the evaluation setting of table 20 in the paper
        num_frames=32,
    ),
    name="tencent/OmniEVIE-4B",
    model_type=["late-interaction"],
    # The model card names no languages; these are the six of ViDoRe V3, on which
    # the paper reports results.
    languages=_EVIE_LANGUAGES,
    revision="5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2",
    release_date="2026-11-24",
    modalities=["image", "text", "video"],
    n_parameters=4_544_510_464,
    n_embedding_parameters=635_699_200,  # vocab 248320 x hidden 2560, tied
    memory_usage_mb=9089,
    max_tokens=262144,
    # Prefix-MRL: one Linear(2560, 2048) whose leading slices are valid truncations
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    license="apache-2.0",
    open_weights=True,
    # https://github.com/Tencent/OmniEVIE holds inference and indexing code only
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Sentence Transformers", "Transformers", "safetensors"],
    reference="https://huggingface.co/tencent/OmniEVIE-4B",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,
    # Stage 1 trains on EVIE's visual-document pool (report table 3 repeats the counts of
    # the EVIE paper: 775,635 queries, 175,137 gaining a positive). The "57 public
    # datasets" of the later stages (image, video, text and tool retrieval,
    # classification, QA) are not named in the report.
    training_datasets=EVIE_TRAINING_DATA,
    adapted_from="Qwen/Qwen3.5-4B",
    output_dtypes=OutputDType.FLOAT16,
    extra_requirements_groups=[
        "image",
        "video",
        "colpali_engine>=0.3.18; python_version < '3.15'",
        "torchvision>=0.22.1",
        "transformers>=5.13.1,<6.0.0",
    ],
    citation=_OMNIEVIE_CITATION,
)
