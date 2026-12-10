from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_implementations.qwen3_models import instruction_template
from mteb.models.model_implementations.qwen3_reranker import Qwen3RerankerWrapper
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

LYCHEE_CITATION = """@inproceedings{zhang_phased_2025,
  title={Phased Training for LLM-powered Text Retrieval Models Beyond Data Scaling},
  author={Xin Zhang and Yanzhao Zhang and Wen Xie and Dingkun Long and Mingxin Li and Pengjun Xie and Meishan Zhang and Wenjie Li and Min Zhang},
  booktitle={Second Conference on Language Modeling},
  year={2025},
  url={https://openreview.net/forum?id=NC6G1KCxlt}
}"""

# Source: Table 5 of the paper (https://openreview.net/pdf?id=NC6G1KCxlt).
# Shared by the embedding and the reranking model.
lychee_training_data = {
    # En & Zh cluster
    "MSMARCO",
    "NQ",
    "HotpotQA",
    "FEVER",
    "DuRetrieval",
    "MMarcoRetrieval",
    "MMarcoReranking",
    "T2Retrieval",
    "T2Reranking",
    "CMedQAv2-reranking",
    "CmedqaRetrieval",
    # Multi-CPR
    "EcomRetrieval",
    "MedicalRetrieval",
    "VideoRetrieval",
    # Multilingual cluster
    "MrTidyRetrieval",
    "MIRACLRetrieval",
    "MIRACLReranking",
    "MultiLongDocRetrieval",
    # Code & Tool cluster
    "CodeSearchNetRetrieval",
    "ToolBench",
    # Not in MTEB: TriviaQA, SQuAD, MEDI, AllNLI, SimCLUE, MetaTool, APIGen,
    # Promptriever (MS MARCO based) and ~2M synthetic queries.
}


class LycheeRerankerWrapper(Qwen3RerankerWrapper):
    """Wrapper for vec-ai/lychee-rerank.

    Same yes/no logit scoring as Qwen3-Reranker, with the prompt of the model card
    (https://huggingface.co/vec-ai/lychee-rerank): no empty thinking block in the
    assistant turn and the web search instruction as default. When the task defines a
    query prompt it is used as the instruction, following the instruction retrieval
    setup of the paper.
    """

    default_instruction = (
        "Given a web search query, retrieve relevant passages that answer the query"
    )

    def __init__(self, model_name_or_path: str, **kwargs: Any):
        super().__init__(model_name_or_path, **kwargs)
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n"
        self.suffix_tokens = self.tokenizer.encode(
            self.suffix, add_special_tokens=False
        )
        self._task_instruction = self.default_instruction

    def format_instruction(  # type: ignore[override]
        self, instruction: str | None, query: str, doc: str
    ) -> str:
        if instruction is None:
            instruction = self._task_instruction
        return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"

    @classmethod
    def _get_task_instruction(cls, task_metadata: TaskMetadata) -> str:
        prompt = task_metadata.prompt
        if isinstance(prompt, dict):
            prompt = prompt.get("query")
        return prompt or cls.default_instruction

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        show_progress_bar: bool = True,
    ) -> Array:
        self._task_instruction = self._get_task_instruction(task_metadata)
        return super().predict(
            inputs1,
            inputs2,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )


lychee_embed = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=instruction_template,
        apply_instruction_to_passages=False,
        max_seq_length=8192,
        model_kwargs={"dtype": OutputDType.BF16},
    ),
    name="vec-ai/lychee-embed",
    model_type=["dense"],
    languages=None,  # Qwen2.5 languages, 100+ per the model card
    open_weights=True,
    revision="767e2506154b676fcbfbc76adc34c5aea8902705",
    release_date="2025-08-15",
    n_parameters=1543298048,
    n_embedding_parameters=232957440,
    memory_usage_mb=2944,
    embed_dim=1536,
    max_tokens=8192,
    license="apache-2.0",
    reference="https://huggingface.co/vec-ai/lychee-embed",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=lychee_training_data,
    adapted_from="Qwen/Qwen2.5-1.5B",
    modalities=["text"],
    citation=LYCHEE_CITATION,
)

lychee_rerank = ModelMeta(
    loader=LycheeRerankerWrapper,
    loader_kwargs=dict(
        dtype=OutputDType.BF16,
    ),
    name="vec-ai/lychee-rerank",
    model_type=["cross-encoder"],
    languages=None,  # Qwen2.5 languages, 100+ per the model card
    open_weights=True,
    revision="8d3029f0cde0938d8bf457ccc755342c197395a7",
    release_date="2025-08-15",
    n_parameters=1543298048,
    n_embedding_parameters=232957440,
    memory_usage_mb=2944,
    embed_dim=None,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/vec-ai/lychee-rerank",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=lychee_training_data,
    adapted_from="Qwen/Qwen2.5-1.5B-Instruct",
    modalities=["text"],
    citation=LYCHEE_CITATION,
)
