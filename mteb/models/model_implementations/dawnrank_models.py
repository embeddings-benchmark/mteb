from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import CrossEncoderWrapper
from mteb.types import OutputDType

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

TASK_INSTRUCTIONS = {
    "T2Reranking": "Given a Chinese search query, retrieve web passages that answer the query",
    "MMarcoReranking": "Given a Chinese search query, retrieve web passages that answer the query",
    "CMedQAv1-reranking": "Given a Chinese community medical question, retrieve replies that best answer the question",
    "CMedQAv2-reranking": "Given a Chinese community medical question, retrieve replies that best answer the question",
    "T2Retrieval": "Given a Chinese search query, retrieve web passages that answer the query",
    "MMarcoRetrieval": "Given a Chinese search query, retrieve web passages that answer the query",
    "DuReader": "Given a Chinese search query, retrieve web passages that answer the query",
    "DuRetrieval": "Given a Chinese search query, retrieve web passages that answer the query",
    "CovidRetrieval": "Given a question on COVID-19, retrieve news articles that answer the question",
    "CmedqaRetrieval": "Given a Chinese community medical question, retrieve replies that best answer the question",
    "EcomRetrieval": "Given a user query from an e-commerce website, retrieve description sentences of relevant products",
    "MedicalRetrieval": "Given a medical question, retrieve user replies that best answer the question",
    "VideoRetrieval": "Given a video search query, retrieve the titles of relevant videos",
}

DAWNRANK_LANGS = [
    "zho-Hans",
    "eng-Latn",
    "fra-Latn",
    "rus-Cyrl",
    "deu-Latn",
    "jpn-Jpan",
    "kor-Hang",
]

# Canonical MTEB v2.27 task IDs corresponding to the open-source training sets used in DawnRank distillation:
# - zh_ir: T2Ranking, DuReader, mMARCO-zh, cMedQA-v1/v2
# - en_ir: MSMARCO, NQ, HotpotQA, FEVER
# - multi_ir: MIRACL, Mr.TyDi
# - sts_cap (general_finetune subset): ATEC, BQ, LCQMC, PAWSX, AFQMC, STSB (zh)
# Note: Non-MTEB sources (`nli_simcse` English MNLI+SNLI triplets and `jhu-clsp/FollowIR-train` TREC 2012-2014
# narratives, disjoint from Core17/News21/Robust04 evaluation topics) are disclosed in the model card & PR notes.
DAWNRANK_FINETUNE_TRAINING_DATA = {
    "MSMARCO",
    "MSMARCOHardNegatives",
    "MMarcoRetrieval",
    "MMarcoReranking",
    "T2Retrieval",
    "T2Reranking",
    "DuRetrieval",
    "CmedqaRetrieval",
    "CMedQAv1-reranking",
    "CMedQAv2-reranking",
    "NQ",
    "NQHardNegatives",
    "HotpotQA",
    "HotpotQAHardNegatives",
    "FEVER",
    "FEVERHardNegatives",
    "MIRACLRetrieval",
    "MIRACLRetrievalHardNegatives",
    "MIRACLReranking",
    "MrTidyRetrieval",
    "ATEC",
    "BQ",
    "LCQMC",
    "PAWSX",
    "AFQMC",
    "STSB",
}

# Inherited pre-finetuning tasks from Qwen/Qwen3-Reranker-0.6B (arXiv:2506.05176; using canonical CodeSearchNetRetrieval).
DAWNRANK_QWEN3_LINEAGE_TRAINING_DATA = DAWNRANK_FINETUNE_TRAINING_DATA | {
    "MultiLongDocRetrieval",
    "CodeSearchNetRetrieval",
}


class DawnRankReranker(CrossEncoderWrapper):
    """CrossEncoderWrapper subclass for DawnRank generative rerankers.

    The checkpoints expose a standard ``sentence_transformers.CrossEncoder``
    (``Transformer`` + ``LogitScore`` over ``yes``/``no`` logits with FP32
    scoring-head upcast handled by ``CrossEncoderWrapper``). This thin subclass
    only resolves task-level instructions (and per-query instructions on
    instruction-reranking tasks such as FollowIR).
    """

    def __init__(
        self,
        model: str | CrossEncoder,
        revision: str | None = None,
        device: str | None = None,
        *,
        default_instruction: str = DEFAULT_INSTRUCTION,
        use_instructions: bool = True,
        use_metadata_prompt: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, revision=revision, device=device, **kwargs)
        self.default_instruction = default_instruction
        self.use_instructions = use_instructions
        self.use_metadata_prompt = use_metadata_prompt

    def get_task_instruction(self, task_metadata: TaskMetadata) -> str:
        task_name = getattr(task_metadata, "name", "") or ""
        if task_name in TASK_INSTRUCTIONS:
            return TASK_INSTRUCTIONS[task_name]
        if self.use_metadata_prompt:
            prompt = getattr(task_metadata, "prompt", None)
            if isinstance(prompt, dict):
                prompt = prompt.get("query") or next(iter(prompt.values()), None)
            if isinstance(prompt, str) and prompt.strip():
                return prompt.strip()
        return self.default_instruction

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        task_instruction = (
            self.get_task_instruction(task_metadata)
            if self.use_instructions
            else self.default_instruction
        )
        has_per_query_instruction = (
            self.use_instructions
            and "prompt" not in kwargs
            and hasattr(inputs1, "dataset")
            and hasattr(inputs1.dataset, "features")
            and "instruction" in inputs1.dataset.features
        )
        if not has_per_query_instruction:
            kwargs.setdefault("prompt", task_instruction)
            return super().predict(
                inputs1,
                inputs2,
                task_metadata=task_metadata,
                hf_split=hf_split,
                hf_subset=hf_subset,
                prompt_type=prompt_type,
                **kwargs,
            )

        import numpy as np
        from tqdm.auto import tqdm

        show_progress_bar = kwargs.pop("show_progress_bar", True)
        scores = []
        for q_batch, d_batch in tqdm(
            zip(inputs1, inputs2, strict=True),
            total=len(inputs1),
            desc="Scoring pairs",
            disable=not show_progress_bar,
        ):
            queries = q_batch["text"] if "text" in q_batch else q_batch["query"]
            instructions = q_batch["instruction"]
            docs = d_batch["text"]
            messages = [
                [
                    {
                        "role": "system",
                        "content": inst
                        if (inst is not None and str(inst))
                        else task_instruction,
                    },
                    {"role": "query", "content": self.query_prefix + query},
                    {"role": "document", "content": self.passage_prefix + doc},
                ]
                for inst, query, doc in zip(instructions, queries, docs, strict=True)
            ]
            scores.append(
                np.asarray(
                    self.model.predict(
                        messages,
                        prompt="",
                        show_progress_bar=False,
                        **kwargs,
                    )
                )
            )
        return np.concatenate(scores) if scores else np.array([], dtype=np.float32)


# Cross-lineage weight-space soup: 0.55 * DawnRank-0.6B-v5 (Yuanbao-Search/Yuanbao-Reranker-0.6B)
# + 0.45 * Qwen3-Reranker-0.6B derivative, evaluated under the primary `\n\n` template.
dawnrank_0_6b = ModelMeta(
    loader=DawnRankReranker,
    loader_kwargs={
        "model_kwargs": {"dtype": OutputDType.BF16},
    },
    name="yingchen-ai/DawnRank-0.6B",
    model_type=["cross-encoder"],
    modalities=["text"],
    languages=DAWNRANK_LANGS,
    open_weights=True,
    revision="a02f2cc561edd8146804a0c799214aaaa8dd06cc",
    release_date="2026-12-03",
    n_parameters=595776512,
    n_embedding_parameters=155309056,
    memory_usage_mb=1136.0,
    max_tokens=2048,
    embed_dim=None,
    license="apache-2.0",
    reference="https://huggingface.co/yingchen-ai/DawnRank-0.6B",
    similarity_fn_name=None,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/yingchen066/DawnRank",
    public_training_data="https://huggingface.co/datasets/yingchen-ai/DawnRank-Distill-Data",
    training_datasets=DAWNRANK_QWEN3_LINEAGE_TRAINING_DATA,
    adapted_from="Yuanbao-Search/Yuanbao-Reranker-0.6B",
    superseded_by=None,
    citation=None,
    contacts=["yingchen066"],
    extra_requirements_groups=["sentence-transformers>=6"],
)

dawnrank_4b = ModelMeta(
    loader=DawnRankReranker,
    loader_kwargs={
        "model_kwargs": {"dtype": OutputDType.BF16},
    },
    name="yingchen-ai/DawnRank-4B",
    model_type=["cross-encoder"],
    modalities=["text"],
    languages=DAWNRANK_LANGS,
    open_weights=True,
    revision="c003646cb829d05c867bdefd0a8a02522e16da80",
    release_date="2026-12-03",
    n_parameters=4021784576,
    n_embedding_parameters=388272640,
    memory_usage_mb=7671.0,
    max_tokens=2048,
    embed_dim=None,
    license="apache-2.0",
    reference="https://huggingface.co/yingchen-ai/DawnRank-4B",
    similarity_fn_name=None,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/yingchen066/DawnRank",
    public_training_data="https://huggingface.co/datasets/yingchen-ai/DawnRank-Distill-Data",
    training_datasets=DAWNRANK_FINETUNE_TRAINING_DATA,
    adapted_from="Yuanbao-Search/Yuanbao-Reranker-4B",
    superseded_by=None,
    citation=None,
    contacts=["yingchen066"],
    extra_requirements_groups=["sentence-transformers>=6"],
)
