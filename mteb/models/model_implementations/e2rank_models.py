"""E2Rank embedding models (https://github.com/Alibaba-NLP/E2Rank, arXiv:2510.22733).

Qwen3-based text encoders trained either with Stage-I contrastive learning alone
(`*-Embedding-Only`) or jointly with Stage-II listwise RankNet + InfoNCE supervision.
Unlike Qwen3-Embedding, the checkpoints' tokenizers do not auto-append `<|endoftext|>`,
so `<|endoftext|>` is appended explicitly before left-padded last-token pooling and L2
normalization, matching `eval_mteb/qwen3_embedding_model.py` and the model card.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

from .e5_instruct import E5_MISTRAL_TRAINING_DATA

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs

_EOS_SUFFIX = "<|endoftext|>"


class E2RankWrapper(AbsEncoder):
    """Wrapper for Alibaba-NLP E2Rank Qwen3 text embedding checkpoints."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        *,
        max_seq_length: int = 8192,
        apply_instruction_to_passages: bool = False,
        prompts_dict: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from sentence_transformers.util import get_device_name
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or get_device_name()
        self.max_seq_length = max_seq_length
        self.apply_instruction_to_passages = apply_instruction_to_passages
        self.prompts_dict = prompts_dict
        self.instruction_template = "Instruct: {instruction}\nQuery:"

        dtype = kwargs.pop(
            "dtype",
            kwargs.pop(
                "torch_dtype",
                torch.float32 if self.device == "cpu" else torch.bfloat16,
            ),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            padding_side="left",
        )
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                revision=revision,
                torch_dtype=dtype,
                **kwargs,
            )
            .to(self.device)
            .eval()
        )

    def _resolve_prefix(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str:
        if (
            not self.apply_instruction_to_passages
            and prompt_type == PromptType.document
        ):
            return ""
        instruction = self.get_instruction(task_metadata, prompt_type)
        if not instruction or not instruction.strip():
            return ""
        return self.format_instruction(instruction.strip(), prompt_type)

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
        import torch.nn.functional as F

        show_progress_bar = bool(kwargs.get("show_progress_bar", True))
        prefix = self._resolve_prefix(task_metadata, prompt_type)

        all_embeddings: list[torch.Tensor] = []
        with torch.inference_mode():
            for batch in tqdm(inputs, disable=not show_progress_bar):
                texts = [f"{prefix}{text}{_EOS_SUFFIX}" for text in batch["text"]]
                encoded = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"]
                if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                    pooled = hidden[:, -1]
                else:
                    seq_lengths = mask.sum(dim=1) - 1
                    row_idx = torch.arange(hidden.shape[0], device=hidden.device)
                    pooled = hidden[row_idx, seq_lengths]
                normalized = F.normalize(pooled.float(), p=2, dim=-1)
                all_embeddings.append(normalized.cpu())

        return torch.cat(all_embeddings, dim=0).numpy()


_E2RANK_CITATION = """@misc{liu_e2rank_2025,
  archivePrefix = {arXiv},
  author = {Liu, Qi and Zhang, Yanzhao and Li, Mingxin and Long, Dingkun and Xie, Pengjun and Mao, Jiaxin},
  eprint = {2510.22733},
  primaryClass = {cs.IR},
  title = {E2Rank: Unifying Text Embedding and Listwise Reranking for Effective and Efficient Search},
  url = {https://arxiv.org/abs/2510.22733},
  year = {2025},
}"""

# Stage I trains on the public portion of the E5 mixture (table 12 in arXiv:2510.22733:
# NLI, DuReader, ELI5, FEVER, HotpotQA, MIRACL, Mr.TyDi, MS MARCO, NQ, QuoraDuplicates,
# SQuAD, T2Ranking, TriviaQA); Stage II adds listwise RankNet supervision on MS MARCO,
# HotpotQA, MIRACL, NQ, TriviaQA, DuReader, and T2Ranking (table 13).
_E2RANK_STAGE1_TRAINING_DATA = E5_MISTRAL_TRAINING_DATA | {
    "AllNLI",
    "DuRetrieval",
    "QuoraRetrieval",
    "T2Retrieval",
}

_E2RANK_STAGE2_TRAINING_DATA = _E2RANK_STAGE1_TRAINING_DATA | {
    "MMarcoReranking",
    "T2Reranking",
}

_E2RANK_LANGUAGES = ["eng-Latn", "zho-Hans"]

# BRIGHT task prompts used in Alibaba-NLP/E2Rank eval_mteb/run_mteb.py (lines 607-620).
_E2RANK_PROMPTS = {
    "BrightAopsRetrieval": "Given a Math problem, retrieve relevant examples that help answer the problem.",
    "BrightBiologyRetrieval": "Given a post, retrieve relevant passages that help answer the post.",
    "BrightEarthScienceRetrieval": "Given a post, retrieve relevant passages that help answer the post.",
    "BrightEconomicsRetrieval": "Given a economics post, retrieve relevant passages that help answer the post.",
    "BrightLeetcodeRetrieval": "Given a coding problem, retrieve relevant examples that help answer the problem.",
    "BrightPonyRetrieval": "Given a question about pony program language, retrieve relevant passages that help answer the question.",
    "BrightPsychologyRetrieval": "Given a psychology post, retrieve relevant passages that help answer the post.",
    "BrightRoboticsRetrieval": "Given a robotics post, retrieve relevant passages that help answer the post.",
    "BrightStackoverflowRetrieval": "Given a stackoverflow post, retrieve relevant passages that help answer the post.",
    "BrightSustainableLivingRetrieval": "Given a sustainable_living post, retrieve relevant passages that help answer the post.",
    "BrightTheoremQAQuestionsRetrieval": "Given a Math problem, retrieve relevant examples that help answer the problem.",
    "BrightTheoremQATheoremsRetrieval": "Given a Math problem, retrieve relevant theorems that help answer the problem.",
}

e2rank_0_6b = ModelMeta(
    loader=E2RankWrapper,
    loader_kwargs=dict(prompts_dict=_E2RANK_PROMPTS),
    name="Alibaba-NLP/E2Rank-0.6B",
    model_type=["dense"],
    languages=_E2RANK_LANGUAGES,
    open_weights=True,
    revision="7c82f7c8a74f14edcb5668ebe928d6865874afd5",
    release_date="2025-10-24",
    n_parameters=596_049_920,
    n_embedding_parameters=155_582_464,
    memory_usage_mb=1137,
    embed_dim=1024,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-0.6B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data="https://huggingface.co/datasets/Alibaba-NLP/E2Rank_ranking_datasets",
    training_datasets=_E2RANK_STAGE2_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-0.6B",
    citation=_E2RANK_CITATION,
)

e2rank_4b = ModelMeta(
    loader=E2RankWrapper,
    loader_kwargs=dict(prompts_dict=_E2RANK_PROMPTS),
    name="Alibaba-NLP/E2Rank-4B",
    model_type=["dense"],
    languages=_E2RANK_LANGUAGES,
    open_weights=True,
    revision="a391c990dc87ec26d3d664ed9a2fe67e98e75e61",
    release_date="2025-10-24",
    n_parameters=4_022_468_096,
    n_embedding_parameters=388_956_160,
    memory_usage_mb=7672,
    embed_dim=2560,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-4B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data="https://huggingface.co/datasets/Alibaba-NLP/E2Rank_ranking_datasets",
    training_datasets=_E2RANK_STAGE2_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-4B",
    citation=_E2RANK_CITATION,
)

e2rank_8b = ModelMeta(
    loader=E2RankWrapper,
    loader_kwargs=dict(prompts_dict=_E2RANK_PROMPTS),
    name="Alibaba-NLP/E2Rank-8B",
    model_type=["dense"],
    languages=_E2RANK_LANGUAGES,
    open_weights=True,
    revision="b1801330d5b0051ce0357e2a6c534917b1775fe4",
    release_date="2025-10-24",
    n_parameters=7_568_405_504,
    n_embedding_parameters=622_329_856,
    memory_usage_mb=14436,
    embed_dim=4096,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-8B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data="https://huggingface.co/datasets/Alibaba-NLP/E2Rank_ranking_datasets",
    training_datasets=_E2RANK_STAGE2_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-8B",
    citation=_E2RANK_CITATION,
)

e2rank_0_6b_embedding_only = ModelMeta(
    loader=E2RankWrapper,
    loader_kwargs=dict(prompts_dict=_E2RANK_PROMPTS),
    name="Alibaba-NLP/E2Rank-0.6B-Embedding-Only",
    model_type=["dense"],
    languages=_E2RANK_LANGUAGES,
    open_weights=True,
    revision="566ed180c9cc88a0f82a146e44d4a8ec20d363fd",
    release_date="2025-10-24",
    n_parameters=751_632_384,
    n_embedding_parameters=155_582_464,
    memory_usage_mb=1434,
    embed_dim=1024,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-0.6B-Embedding-Only",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data=None,
    training_datasets=_E2RANK_STAGE1_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-0.6B",
    citation=_E2RANK_CITATION,
)

e2rank_4b_embedding_only = ModelMeta(
    loader=E2RankWrapper,
    loader_kwargs=dict(prompts_dict=_E2RANK_PROMPTS),
    name="Alibaba-NLP/E2Rank-4B-Embedding-Only",
    model_type=["dense"],
    languages=_E2RANK_LANGUAGES,
    open_weights=True,
    revision="375c02f3fc8c750230460c6d73c825523c6d8db8",
    release_date="2025-10-24",
    n_parameters=4_022_468_096,
    n_embedding_parameters=388_956_160,
    memory_usage_mb=7672,
    embed_dim=2560,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-4B-Embedding-Only",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data=None,
    training_datasets=_E2RANK_STAGE1_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-4B",
    citation=_E2RANK_CITATION,
)

e2rank_8b_embedding_only = ModelMeta(
    loader=E2RankWrapper,
    loader_kwargs=dict(prompts_dict=_E2RANK_PROMPTS),
    name="Alibaba-NLP/E2Rank-8B-Embedding-Only",
    model_type=["dense"],
    languages=_E2RANK_LANGUAGES,
    open_weights=True,
    revision="2ab42a57cfda490f3a2853ee277681543b5dfd7f",
    release_date="2025-10-24",
    n_parameters=8_190_735_360,
    n_embedding_parameters=622_329_856,
    memory_usage_mb=15623,
    embed_dim=4096,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-8B-Embedding-Only",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data=None,
    training_datasets=_E2RANK_STAGE1_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-8B",
    citation=_E2RANK_CITATION,
)
