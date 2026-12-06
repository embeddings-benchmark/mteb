from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from mteb._log_once import LogOnce
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    MultiVectorWrapper,
    _select_encode_function,
)
from mteb.types import OutputDType

from .colqwen_models import ColQwen3_5Wrapper

if TYPE_CHECKING:
    from PIL import Image
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType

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


def _sdpa_without_flash_attn(attn_implementation: str) -> str:
    """Fall back to sdpa when flash_attention_2, which the EVIE releases use, is not installed.

    Under bf16 the two kernels differ enough to move a ViDoRe v3 domain by about 0.15 nDCG@10.
    """
    from transformers.utils.import_utils import is_flash_attn_2_available

    if attn_implementation == "flash_attention_2" and not is_flash_attn_2_available():
        logger.warning(
            "flash_attention_2 is not available; falling back to "
            "attn_implementation='sdpa'. The reported EVIE and OmniEVIE results use "
            "flash_attention_2, and under bf16 sdpa gives slightly different "
            "embeddings. Install `flash-attn` to reproduce them exactly."
        )
        return "sdpa"
    return attn_implementation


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
        attn_implementation = _sdpa_without_flash_attn(attn_implementation)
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


# Video constants of the OmniEVIE release, all from
# https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/media.py#L24-L28
_OMNIEVIE_PATCH = 32  # one visual token covers 32 x 32 pixels
_OMNIEVIE_FRAME_MIN_SIDE = 336  # short clips are upscaled to this short side
_OMNIEVIE_SHORT_CLIP_MAX_FRAMES = 16
_OMNIEVIE_MIN_SIDE_FLOOR = 224  # a clip is never downscaled below this short side


def _omnievie_prepare_frames(
    frames: list[Image.Image], token_cap: int
) -> list[Image.Image]:
    """Size one clip's frames for the native video encoder, as the OmniEVIE release does.

    Mirrors `prepare_frames`: short low-resolution clips are upscaled, the frame
    count is made even (the vision encoder merges frame pairs) and a clip over the
    token cap is downscaled, never frame-dropped.
    https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/media.py#L127-L145
    """
    from PIL import Image

    def resize(image: Image.Image, factor: float) -> Image.Image:
        w, h = image.size
        return image.resize(
            (
                max(_OMNIEVIE_PATCH, round(w * factor)),
                max(_OMNIEVIE_PATCH, round(h * factor)),
            ),
            Image.Resampling.BICUBIC,
        )

    frames = [image.convert("RGB") for image in frames]
    w, h = frames[0].size
    if len(frames) <= _OMNIEVIE_SHORT_CLIP_MAX_FRAMES and min(w, h) < (
        _OMNIEVIE_FRAME_MIN_SIDE
    ):
        factor = _OMNIEVIE_FRAME_MIN_SIDE / min(w, h)
        frames = [resize(image, factor) for image in frames]
    if len(frames) % 2:
        frames.append(frames[-1])
    w, h = frames[0].size
    tokens = (
        (len(frames) / 2) * max(1, w // _OMNIEVIE_PATCH) * max(1, h // _OMNIEVIE_PATCH)
    )
    if tokens > token_cap:
        factor = max((token_cap / tokens) ** 0.5, _OMNIEVIE_MIN_SIDE_FLOOR / min(w, h))
        if factor < 1.0:
            frames = [resize(image, factor) for image in frames]
    return frames


class OmniEvieWrapper(MultiVectorWrapper):
    """OmniEVIE in its uncompressed ("Full") mode, loaded as a sentence-transformers `MultiVectorEncoder`.

    The generic `MultiVectorWrapper` is extended with what the release does and the model
    card's example relies on: one input per forward pass (padding perturbs the
    linear-attention layers), the `query_video` prompt for text-to-video queries, the
    authors' video sampling and sizing, and image-only encoding of documents that also
    carry text, which the chat template refuses. The compressed index of the `omnievie`
    package (ST-HAC pooling and the query gate) is not part of this wrapper.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        embed_dim: int | None = None,
        torch_dtype: str = OutputDType.BF16,
        attn_implementation: str = "flash_attention_2",
        num_frames: int = 32,
        video_token_cap: int = 14400,
        corpus_chunk_size: int = 256,
        **kwargs: Any,
    ):
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/encoder.py#L69-L71
        model_kwargs = {
            "dtype": OutputDType(torch_dtype).get_dtype(),
            "attn_implementation": _sdpa_without_flash_attn(attn_implementation),
            **kwargs.pop("model_kwargs", {}),
        }
        super().__init__(
            model_name,
            revision=revision,
            device=device,
            corpus_chunk_size=corpus_chunk_size,
            num_frames=num_frames,
            model_kwargs=model_kwargs,
            truncate_dim=embed_dim,
            **kwargs,
        )
        self.video_token_cap = video_token_cap
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/backbone.py#L54-L57
        self.model.to(dtype=model_kwargs["dtype"])

        backbone = self.model[0].auto_model
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/backbone.py#L33-L41
        _enable_bidirectional_attention(backbone)

        def reset_rope_deltas(module: Any, args: Any, kwargs: Any) -> None:  # noqa: ANN401
            # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/encoder.py#L82-L83
            module.rope_deltas = None

        if hasattr(backbone, "rope_deltas"):
            backbone.register_forward_pre_hook(reset_rope_deltas, with_kwargs=True)

    def _video_input(self, frames: Any, indices: list[int]) -> dict[str, Any]:  # noqa: ANN401
        """One sampled clip as the pre-sampled video input of sentence-transformers."""
        from PIL import Image

        # FramesCollator repeats frames of a short clip; the release keeps it as it is:
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/media.py#L154-L160
        keep = [
            i for i, index in enumerate(indices) if i == 0 or index != indices[i - 1]
        ]
        clip = _omnievie_prepare_frames(
            [Image.fromarray(frames[i].permute(1, 2, 0).cpu().numpy()) for i in keep],
            self.video_token_cap,
        )
        # Frames are numbered at one per second, whatever the source timing:
        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/processing.py#L80-L97
        metadata = {
            "fps": 1.0,
            "total_num_frames": len(clip),
            "frames_indices": list(range(len(clip))),
            "duration": float(len(clip)),
        }
        return {"array": clip, "video_metadata": metadata}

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
        from tqdm.auto import tqdm

        from mteb.models.modality_collators import FramesCollator
        from mteb.types import PromptType

        log_once = LogOnce(logger)
        features = inputs.dataset.features  # type: ignore[attr-defined]
        is_query = prompt_type == PromptType.query
        has_text = "text" in features
        media = (
            "video" if "video" in features else "image" if "image" in features else None
        )
        if media == "video":
            inputs.collate_fn = FramesCollator(num_frames=self.num_frames)
        if media is None and not has_text:
            raise ValueError(
                f"OmniEVIE encodes text, images and video, but task '{task_metadata.name}' "
                f"provides {list(features)}."
            )
        use_text = has_text and (is_query or media is None)

        # https://github.com/Tencent/OmniEVIE/blob/af998169e5c5edd50ab1f2b6aa21d2c47e21654a/omnievie/encoder.py#L195-L200
        prompt = None
        if (
            is_query
            and media is None
            and "video" in task_metadata.get_modalities(PromptType.document)
        ):
            prompt = self.model.prompts["query_video"]
        log_once.info(
            f"OmniEVIE: task={task_metadata.name} {prompt_type=} uses {prompt=}"
        )

        if kwargs.get("batch_size", 1) != 1:
            log_once.info(
                "OmniEVIE encodes one input per forward pass (batch_size is only used "
                "to load data): padding changes the output of the linear-attention layers."
            )
        encode_function = _select_encode_function(self.model, prompt_type)

        embeddings: list[Any] = []
        for batch in tqdm(
            inputs,
            desc="Encoding",
            disable=not kwargs.get("show_progress_bar", True),
        ):
            size = len(next(iter(batch.values())))
            samples: list[dict[str, Any]] = [{} for _ in range(size)]
            for index, sample in enumerate(samples):
                if media == "image":
                    sample["image"] = batch["image"][index]
                elif media == "video":
                    sample["video"] = self._video_input(
                        batch["video"][index],
                        batch["video_metadata"][index]["frames_indices"],
                    )
                if use_text and (media is None or batch["text"][index]):
                    sample["text"] = batch["text"][index]
            vectors = encode_function(
                samples, prompt=prompt, batch_size=1, show_progress_bar=False
            )
            embeddings.extend(vector.half().cpu() for vector in vectors)
        return embeddings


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
    extra_requirements_groups=["evie"],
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
    extra_requirements_groups=["evie"],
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
        torch_dtype=OutputDType.BF16,
        # evaluation setting of table 20 in the paper
        num_frames=32,
        video_token_cap=14400,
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
    # The paper says "57 public datasets" without listing them
    training_datasets=None,
    adapted_from="Qwen/Qwen3.5-4B",
    output_dtypes=OutputDType.FLOAT16,
    extra_requirements_groups=["image", "video", "evie"],
    citation=_OMNIEVIE_CITATION,
)
