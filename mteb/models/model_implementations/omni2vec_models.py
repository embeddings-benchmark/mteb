from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator, VideoCollator
from mteb.models.model_implementations.bge_models import bge_m3_training_data
from mteb.models.model_implementations.colpali_models import COLPALI_TRAINING_DATA
from mteb.models.model_implementations.visrag_models import (
    VISRAG_RET_TRAINING_DATASETS,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

# Prompts for the candidate side, by modality, from the model card and the authors'
# evaluation code. Text candidates are encoded without a prompt.
# https://huggingface.co/EIT-NLP/Omni2Vec-3B/blob/1e352a31d81755667fad2826a48eb5e8aca795f0/README.md
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/evaluate.py#L30-L37
IMAGE_PROMPT = (
    "Generate an embedding for the following document, in the format of images:"
)
VIDEO_PROMPT = "Understand the content of the provided video."
AUDIO_PROMPT = "Represent the sound in this recording."
# pixel limits of the card; a video shares MAX_PIXELS across its 8 frames
MIN_PIXELS = 3136
MAX_PIXELS = 1_003_520

# Query instructions of the authors' MMEB-V3 evaluation, for the task families
# that mteb has. Other tasks use their own query prompt.
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/evaluate.py#L36
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/msrvtt_dataset.py#L11
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/msvd_dataset.py#L11
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/src/data/eval_dataset/audio_instruction_utils.py#L13-L15
_VIDEO_QUERY = "Find a video that contains the following visual content:"
_AUDIO_QUERY = (
    "Retrieve audio clips that best match the given textual description.\nQuery:"
)
OMNI2VEC_PROMPTS = {
    "DocumentUnderstanding": "Retrieve documents that best answer the following query:",
    "MSRVTTT2V": _VIDEO_QUERY,
    "DiDeMoT2VRetrieval": _VIDEO_QUERY,
    "DiDeMoT2VRetrieval.v2": _VIDEO_QUERY,
    "VATEXT2VRetrieval": _VIDEO_QUERY,
    "VATEXT2VRetrieval.v2": _VIDEO_QUERY,
    "YouCook2T2VRetrieval": _VIDEO_QUERY,
    "MSVDT2VRetrieval": "Find the video snippet that corresponds to the given summary:",
    "ClothoT2ARetrieval": _AUDIO_QUERY,
    "ClothoT2ARetrieval.v2": _AUDIO_QUERY,
    "AudioCapsT2ARetrieval": _AUDIO_QUERY,
}


class Omni2VecWrapper(AbsEncoder):
    """Omni2Vec: Qwen2.5-Omni Thinker with mean pooling over all positions and L2 normalization.

    Follows the `encode` function of the model card: the chat template without a
    system prompt and without a generation prompt, media placeholders before the
    text, right padding, 8 uniformly sampled video frames, and the card's pixel
    and audio limits.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        # 8 frames per video (inference_config.json)
        num_frames: int = 8,
        # 128 s at 16 kHz, the card's audio max_length
        max_audio_samples: int = 2_048_000,
        # text-only inputs are truncated to 2,048 tokens in the card
        max_text_tokens: int = 2048,
        prompts_dict: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import (
            AutoProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.max_audio_samples = max_audio_samples
        self.max_text_tokens = max_text_tokens
        self.prompts_dict = self.validate_task_to_prompt_name(prompts_dict)

        self.processor = AutoProcessor.from_pretrained(model_name, revision=revision)
        self.processor.tokenizer.padding_side = "right"
        self.sampling_rate = self.processor.feature_extractor.sampling_rate
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_name,
            revision=revision,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **kwargs,
        )
        self.model.to(self.device).eval()
        # only hidden states are used; the Omni thinker forward has no logits_to_keep,
        # so run the LM head on the last position only
        self.model.get_output_embeddings().register_forward_pre_hook(
            lambda _module, args: (args[0][:, -1:, :],)
        )

    @staticmethod
    def _texts(
        batch: BatchedInput, instruction: str, prompt_type: PromptType | None
    ) -> list[str]:
        """Text of each item: the query instruction, or a modality prompt for media candidates."""
        n = len(next(iter(batch.values())))
        texts = batch.get("text") or [None] * n
        out = []
        for i in range(n):
            text = texts[i] or ""
            if prompt_type == PromptType.query:
                text = " ".join(filter(None, [instruction, text]))
            elif not text:
                if batch.get("image") and batch["image"][i] is not None:
                    text = IMAGE_PROMPT
                elif batch.get("video") and batch["video"][i] is not None:
                    text = VIDEO_PROMPT
                elif batch.get("audio") and batch["audio"][i] is not None:
                    text = AUDIO_PROMPT
            # the authors' encoder collapses whitespace, newlines included
            # https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/src/model/processor.py#L84
            out.append(" ".join(text.split()) or " ")
        return out

    def _embed(self, batch: BatchedInput, texts: list[str]) -> torch.Tensor:
        """Embed items that share one media signature."""
        import torch

        images = [x for x in batch.get("image") or [] if x is not None]
        videos = [x for x in batch.get("video") or [] if x is not None]
        audios = [
            a["array"] if isinstance(a, dict) else a
            for a in batch.get("audio") or []
            if a is not None
        ]
        prompts = []
        for i, text in enumerate(texts):
            content: list[dict[str, Any]] = [
                {"type": kind}
                for kind in ("image", "video", "audio")
                if batch.get(kind) and batch[kind][i] is not None
            ]
            content.append({"type": "text", "text": text})
            prompts.append(
                self.processor.tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    chat_template=self.processor.chat_template,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        text_kwargs: dict[str, Any] = {"padding": True, "padding_side": "right"}
        if not (images or videos or audios):
            text_kwargs |= {"truncation": True, "max_length": self.max_text_tokens}
        inputs = self.processor(
            text=prompts,
            images=images or None,
            videos=videos or None,
            audio=audios or None,
            return_tensors="pt",
            text_kwargs=text_kwargs,
            images_kwargs={
                "size": {
                    "shortest_edge": MIN_PIXELS,
                    "longest_edge": MAX_PIXELS,
                }
            },
            # the processor's default minimum for video frames is 128 * 28 * 28 pixels;
            # the card lowers it to the image minimum
            videos_kwargs={
                "size": {
                    "shortest_edge": MIN_PIXELS,
                    "longest_edge": MAX_PIXELS // 8,
                },
                "do_sample_frames": False,
            },
            audio_kwargs={
                "sampling_rate": self.sampling_rate,
                "max_length": self.max_audio_samples,
            },
        ).to(self.device)
        output = self.model(
            **inputs, output_hidden_states=True, use_cache=False, return_dict=True
        )
        hidden = output.hidden_states[-1].float()
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return torch.nn.functional.normalize(pooled, dim=-1).cpu()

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
        import torch

        features = inputs.dataset.features
        if "video" in features:
            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.sampling_rate,
                num_frames=self.num_frames,
                max_samples=self.max_audio_samples,
            )
        elif "audio" in features:
            inputs.collate_fn = AudioCollator(
                target_sampling_rate=self.sampling_rate,
                max_samples=self.max_audio_samples,
            )
        instruction = (
            self.get_task_instruction(task_metadata, prompt_type)
            if prompt_type == PromptType.query
            else ""
        )

        embeddings = []
        with torch.inference_mode():
            for batch in tqdm(inputs, desc="Encoding"):
                texts = self._texts(batch, instruction, prompt_type)
                # rows of mixed-modality datasets can lack a modality; the processor
                # needs one placeholder per media item, so group rows by what they have
                groups: dict[tuple[bool, ...], list[int]] = {}
                for i in range(len(texts)):
                    key = tuple(
                        bool(batch.get(m)) and batch[m][i] is not None
                        for m in ("image", "video", "audio")
                    )
                    groups.setdefault(key, []).append(i)
                out: list[torch.Tensor | None] = [None] * len(texts)
                for idx in groups.values():
                    sub = {
                        k: [v[i] for i in idx]
                        for k, v in batch.items()
                        if k in {"image", "video", "audio"}
                    }
                    vectors = self._embed(sub, [texts[i] for i in idx])
                    for i, vector in zip(idx, vectors, strict=True):
                        out[i] = vector
                embeddings.append(torch.stack(out))  # type: ignore[arg-type]
        return torch.cat(embeddings).numpy()


_OMNI2VEC_CITATION = r"""
@misc{lu_omni2vec_2026,
  archiveprefix = {arXiv},
  author = {Xuan Lu and Haohang Huang and Qiang Li and Weixiong Lin and Anhao Zhao and Junlong Tong and Yuxuan Zhang and Rui Meng and Xiaoyu Shen},
  eprint = {2612.09747},
  primaryclass = {cs.IR},
  title = {Omni2Vec: From Omni-Modal Language Models to Unified Embeddings},
  url = {https://arxiv.org/abs/2612.09747},
  year = {2026},
}
"""

# Training mixture: https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/configs/epoch_counts.csv
# Train splits of the tasks below are used, so their test scores are in-domain.
OMNI2VEC_TRAINING_DATA = (
    {
        # MMEB-train image subsets
        "HatefulMemesI2TRetrieval",
        "HatefulMemesT2IRetrieval",
        "Imagenet1k",
        "Imagenet1kZeroShot",
        "SUN397",
        "SUN397ZeroShot",
        "VOC2007",
        "OKVQAIT2TRetrieval",
        "CIRRIT2IRetrieval",
        "NIGHTSI2IRetrieval",
        "WebQAT2ITRetrieval",
        "WebQAT2TRetrieval",
        "VisualNewsI2TRetrieval",
        "VisualNewsT2IRetrieval",
        "MSCOCOI2TRetrieval",
        "MSCOCOT2IRetrieval",
        # video: MSR-VTT, MSVD and DiDeMo retrieval, Something-Something V2 labels
        "MSRVTTT2V",
        "MSRVTTV2T",
        "MSVDT2VRetrieval",
        "MSVDV2TRetrieval",
        "DiDeMoT2VRetrieval",
        "DiDeMoT2VRetrieval.v2",
        "DiDeMoV2TRetrieval",
        "DiDeMoV2TRetrieval.v2",
        "SomethingSomethingV2Classification",
        # audio: AudioCaps and Clotho captions, class labels of the rest
        "AudioCapsA2TRetrieval",
        "AudioCapsT2ARetrieval",
        "ClothoA2TRetrieval",
        "ClothoA2TRetrieval.v2",
        "ClothoT2ARetrieval",
        "ClothoT2ARetrieval.v2",
        "FSD50K",
        "NSynth",
        "SpeechCommands",
        "SpeechCommandsZeroshotv0.01",
        "SpeechCommandsZeroshotv0.02",
        "UrbanSound8k",
        "UrbanSound8kZeroshot",
        # text: msmarco-w-instructions (Promptriever)
        "MSMARCO",
        # not in mteb: N24News, A-OKVQA, DocVQA, InfographicsVQA, ChartQA, Visual7W,
        # VisDial (MMEB-train), PixMo-Docs, LLaVA-Hound, AVE, SpeechCOCO, InF-IR,
        # ToolRet, Tool-REX, EvoTrain, GAE-Bench
    }
    | bge_m3_training_data
    | COLPALI_TRAINING_DATA
    | VISRAG_RET_TRAINING_DATASETS
)

omni2vec_3b = ModelMeta(
    loader=Omni2VecWrapper,
    loader_kwargs={"prompts_dict": OMNI2VEC_PROMPTS},
    name="EIT-NLP/Omni2Vec-3B",
    revision="1e352a31d81755667fad2826a48eb5e8aca795f0",
    release_date="2026-12-06",
    languages=["eng-Latn"],
    n_parameters=4_703_464_448,
    n_embedding_parameters=311_164_928,
    memory_usage_mb=8971,
    max_tokens=32768,
    embed_dim=2048,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/EIT-NLP/Omni2Vec",
    public_training_data="https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/sources.yaml",
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/EIT-NLP/Omni2Vec-3B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=OMNI2VEC_TRAINING_DATA,
    adapted_from="Qwen/Qwen2.5-Omni-3B",
    modalities=["audio", "image", "text", "video"],
    model_type=["dense"],
    citation=_OMNI2VEC_CITATION,
)

omni2vec_7b = ModelMeta(
    loader=Omni2VecWrapper,
    loader_kwargs={"prompts_dict": OMNI2VEC_PROMPTS},
    name="EIT-NLP/Omni2Vec-7B",
    revision="68af827929b84591ac27ee390b083ce84dcb6cf6",
    release_date="2026-12-06",
    languages=["eng-Latn"],
    n_parameters=8_931_813_888,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=17036,
    max_tokens=32768,
    embed_dim=3584,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/EIT-NLP/Omni2Vec",
    public_training_data="https://github.com/EIT-NLP/Omni2Vec/blob/main/configs/sources.yaml",
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/EIT-NLP/Omni2Vec-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=OMNI2VEC_TRAINING_DATA,
    adapted_from="Qwen/Qwen2.5-Omni-7B",
    modalities=["audio", "image", "text", "video"],
    model_type=["dense"],
    citation=_OMNI2VEC_CITATION,
)
