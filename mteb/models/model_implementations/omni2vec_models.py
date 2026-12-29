from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder, get_prompt_task_name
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

# Prompts for media candidates without text, from the model card and the authors'
# evaluation code. Text candidates are encoded without a prompt.
# https://huggingface.co/EIT-NLP/Omni2Vec-3B/blob/1e352a31d81755667fad2826a48eb5e8aca795f0/README.md
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/evaluate.py#L30-L37
DOCUMENT_PROMPT = (
    "Generate an embedding for the following document, in the format of images:"
)
# natural images: the MMEB candidate instruction (tgt_inst of MSCOCO_t2i, VisualNews_t2i, ...),
# which the authors' converter prepends to the candidate
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/prepare/mmeb_eval.py#L47
IMAGE_PROMPT = "Represent the given image."
VIDEO_PROMPT = "Understand the content of the provided video."
AUDIO_PROMPT = "Represent the sound in this recording."
# pixel limits of the card; a video shares MAX_PIXELS across its 8 frames
MIN_PIXELS = 3136
MAX_PIXELS = 1_003_520

# VisRAG prompts of the authors' evaluate.py, by source: (query prefix, candidate text)
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/src/data/dataset/visrag_dataset.py#L9-L33
_VISRAG_PROMPTS = {
    "VisRAGRetArxivQA": (
        "This query is related to retrieving a relevant figure from an ArXiv research paper. The retrieved figure should contain scientific plots, mathematical visualizations, or experimental results that best address the query:",
        "A figure from a research paper, including plots or experimental results.",
    ),
    "VisRAGRetChartQA": (
        "This query is related to retrieving a relevant chart that visually represents numerical or categorical data. The retrieved chart should contain bar graphs, line charts, or other visual elements necessary to analyze trends, compare values, or extract insights related to the query:",
        "A statistical chart comparing values or analyzing trends.",
    ),
    "VisRAGRetMPDocVQA": (
        "This query is related to retrieving a relevant page from a multi-page document, such as reports, invoices, or research papers. The retrieved document should contain text, tables, or structured information necessary to answer the query:",
        "A page from a multi-page document with text or tables.",
    ),
    "VisRAGRetInfoVQA": (
        "This query is related to retrieving an infographic that visually presents statistical or factual information using charts, icons, and structured layouts. The retrieved image should contain the necessary visual elements to provide the best context for answering the query:",
        "An infographic with structured data, charts, and annotations.",
    ),
    "VisRAGRetPlotQA": (
        "This query relates to retrieving a relevant plot or chart that visually represents numerical data. The retrieved figure should contain the necessary information to analyze trends, compare values, or extract key insights related to the query:",
        "A numerical data visualization, such as bar charts or line graphs.",
    ),
    "VisRAGRetSlideVQA": (
        "This query is related to retrieving a relevant presentation slide that visually presents structured information. The retrieved slide should contain the necessary text, charts, or graphics to provide the best answer to the query:",
        "A presentation slide with text, bullet points, and diagrams.",
    ),
}
# candidate prompts by task, over the modality defaults above
OMNI2VEC_DOCUMENT_PROMPTS = {
    "DocumentUnderstanding": DOCUMENT_PROMPT,
    **{task: doc for task, (_, doc) in _VISRAG_PROMPTS.items()},
}

# Query instructions of the authors' MMEB-V3 evaluation, for the tasks that mteb has.
# Their reported scores (scores/Omni2Vec-*.json) are VLM2Vec eval.py reports, so the
# image, video and audio instructions are the VLM2Vec ones of each dataset.
# Other tasks use their own query prompt.
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/evaluate.py#L30-L37
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/msrvtt_dataset.py#L11
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/msvd_dataset.py#L11
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/didemo_dataset.py#L11
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/vatex_dataset.py#L11
# https://github.com/TIGER-AI-Lab/VLM2Vec/blob/f658ebeb49704784330ffe9e68a10796698d75e3/src/data/eval_dataset/youcook2_dataset.py#L11
# https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/src/data/eval_dataset/audio_instruction_utils.py#L13-L15
# MMEB image instructions: qry_inst of the MMEB-V3 image-query test splits
_DIDEMO_QUERY = "Find a video that includes the following described scenes:"
_VATEX_QUERY = "Select a video that fits the description provided:"
_AUDIO_QUERY = (
    "Retrieve audio clips that best match the given textual description.\nQuery:"
)
OMNI2VEC_PROMPTS = {
    "DocumentUnderstanding": "Retrieve documents that best answer the following query:",
    **{task: query for task, (query, _) in _VISRAG_PROMPTS.items()},
    "MSCOCOT2IRetrieval": "Find me an everyday image that matches the given caption:",
    "MSCOCOI2TRetrieval": "Find an image caption describing the given everyday image.",
    "VisualNewsT2IRetrieval": "Retrieve an image of this news caption.",
    "MSRVTTT2V": "Find a video that contains the following visual content:",
    "DiDeMoT2VRetrieval": _DIDEMO_QUERY,
    "DiDeMoT2VRetrieval.v2": _DIDEMO_QUERY,
    "VATEXT2VRetrieval": _VATEX_QUERY,
    "VATEXT2VRetrieval.v2": _VATEX_QUERY,
    "YouCook2T2VRetrieval": "Find a video that demonstrates the following action while making a recipe:",
    "MSVDT2VRetrieval": "Find the video snippet that corresponds to the given summary:",
    "ClothoT2ARetrieval": _AUDIO_QUERY,
    "ClothoT2ARetrieval.v2": _AUDIO_QUERY,
    "AudioCapsT2ARetrieval": _AUDIO_QUERY,
    "SoundDescsT2ARetrieval": "Retrieve audio samples that best match the given sound description.\nQuery:",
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
        max_audio_samples: int = 128 * 16_000,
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

    def _embed(
        self,
        batch: BatchedInput,
        instruction: str,
        candidate_prompts: dict[str, str],
        prompt_type: PromptType | None,
    ) -> torch.Tensor:
        import torch

        n = len(next(iter(batch.values())))
        media = {m: batch.get(m) or [None] * n for m in ("image", "video", "audio")}
        texts = batch.get("text") or [None] * n
        prompts = []
        for i in range(n):
            kinds = [m for m in media if media[m][i] is not None]
            text = texts[i] or ""
            if prompt_type == PromptType.query:
                text = " ".join(filter(None, [instruction, text]))
            elif not text and kinds:
                text = candidate_prompts[kinds[0]]
            # the authors' encoder collapses whitespace, newlines included
            # https://github.com/EIT-NLP/Omni2Vec/blob/7abe43964a3f6624c9cc6fa31e65a68fb624b743/src/model/processor.py#L84
            content = [{"type": kind} for kind in kinds]
            content.append({"type": "text", "text": " ".join(text.split()) or " "})
            prompts.append(
                self.processor.tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    chat_template=self.processor.chat_template,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        # the processor takes the media of all rows in placeholder order
        items = {m: [x for x in media[m] if x is not None] for m in media}
        items["audio"] = [
            a["array"] if isinstance(a, dict) else a for a in items["audio"]
        ]
        # the processor pads on the left by default
        text_kwargs: dict[str, Any] = {"padding": True, "padding_side": "right"}
        if not any(items.values()):
            text_kwargs |= {"truncation": True, "max_length": self.max_text_tokens}
        inputs = self.processor(
            text=prompts,
            images=items["image"] or None,
            videos=items["video"] or None,
            audio=items["audio"] or None,
            return_tensors="pt",
            text_kwargs=text_kwargs,
            images_kwargs={
                "size": {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
            },
            # the processor's default minimum for video frames is 128 * 28 * 28 pixels;
            # the card lowers it to the image minimum
            videos_kwargs={
                "size": {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS // 8}
            },
            audio_kwargs={"max_length": self.max_audio_samples},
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

        sampling_rate = self.processor.feature_extractor.sampling_rate
        features = inputs.dataset.features
        if "video" in features:
            inputs.collate_fn = VideoCollator(
                target_sampling_rate=sampling_rate,
                num_frames=self.num_frames,
                max_samples=self.max_audio_samples,
            )
        elif "audio" in features:
            inputs.collate_fn = AudioCollator(
                target_sampling_rate=sampling_rate,
                max_samples=self.max_audio_samples,
            )
        instruction = (
            self.get_task_instruction(task_metadata, prompt_type)
            if prompt_type == PromptType.query
            else ""
        )
        candidate_prompts = {
            "image": OMNI2VEC_DOCUMENT_PROMPTS.get(
                get_prompt_task_name(task_metadata.name),
                OMNI2VEC_DOCUMENT_PROMPTS.get(task_metadata.type, IMAGE_PROMPT),
            ),
            "video": VIDEO_PROMPT,
            "audio": AUDIO_PROMPT,
        }
        with torch.inference_mode():
            embeddings = [
                self._embed(batch, instruction, candidate_prompts, prompt_type)
                for batch in tqdm(inputs, desc="Encoding")
            ]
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
        # video: MSR-VTT, MSVD and DiDeMo retrieval (the audio variants use the same
        # videos), Something-Something V2 labels
        "MSRVTTT2V",
        "MSRVTTV2T",
        "MSRVTTA2V",
        "MSRVTTAT2V",
        "MSRVTTT2VA",
        "MSRVTTV2A",
        "MSRVTTVA2T",
        "MSRVTTVT2A",
        "MSVDT2VRetrieval",
        "MSVDV2TRetrieval",
        "DiDeMoT2VRetrieval",
        "DiDeMoT2VRetrieval.v2",
        "DiDeMoV2TRetrieval",
        "DiDeMoV2TRetrieval.v2",
        "DiDeMoA2VRetrieval",
        "DiDeMoA2VRetrieval.v2",
        "DiDeMoAT2VRetrieval",
        "DiDeMoAT2VRetrieval.v2",
        "DiDeMoT2VARetrieval",
        "DiDeMoT2VARetrieval.v2",
        "DiDeMoV2ARetrieval",
        "DiDeMoV2ARetrieval.v2",
        "DiDeMoVA2TRetrieval",
        "DiDeMoVA2TRetrieval.v2",
        "DiDeMoVT2ARetrieval",
        "DiDeMoVT2ARetrieval.v2",
        "SomethingSomethingV2Classification",
        # audio: AudioCaps and Clotho captions (AudioCapsAV uses the same clips),
        # AVE audio-video pairs, SpeechCOCO spoken captions, class labels of the rest
        "AudioCapsA2TRetrieval",
        "AudioCapsT2ARetrieval",
        "AudioCapsAVA2VRetrieval",
        "AudioCapsAVAT2VRetrieval",
        "AudioCapsAVT2VARetrieval",
        "AudioCapsAVT2VRetrieval",
        "AudioCapsAVV2ARetrieval",
        "AudioCapsAVV2TRetrieval",
        "AudioCapsAVVA2TRetrieval",
        "AudioCapsAVVT2ARetrieval",
        "AVEDatasetAudioVideoClustering",
        "AVEDatasetClassification",
        "AVEDatasetVAPairClassification",
        "AVEDatasetVPairClassification",
        "AVEDatasetVideoClassification",
        "AVEDatasetVideoClustering",
        "AVEDatasetVideoZeroShot",
        "AVEDatasetZeroShot",
        "SpeechCocoA2IRetrieval",
        "SpeechCocoI2ARetrieval",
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
        # VisDial (MMEB-train), PixMo-Docs, LLaVA-Hound, InF-IR,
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
    # the processors ignore size= before transformers 4.57
    extra_requirements_groups=["transformers>=5"],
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
    # the processors ignore size= before transformers 4.57
    extra_requirements_groups=["transformers>=5"],
)
