from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta

from .rerankers_custom import RerankerWrapper

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)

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


class DawnRankReranker(RerankerWrapper):
    """Reference MTEB cross-encoder wrapper for the DawnRank generative reranker series."""

    SYSTEM_PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
        'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        *,
        prompt_sep: str = "\n\n",
        default_instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
        use_metadata_prompt: bool = True,
        use_raw_query_column: bool = False,
        max_length: int = 2048,
        batch_size: int = 64,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        super().__init__(model_name, batch_size=batch_size, **kwargs)
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        dtype = (
            self.fp_options
            if isinstance(self.fp_options, torch.dtype)
            else torch.bfloat16
        )
        self.prompt_sep = prompt_sep
        self.default_instruction = default_instruction
        self.use_metadata_prompt = use_metadata_prompt
        self.use_raw_query_column = use_raw_query_column
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_name, revision=revision, torch_dtype=dtype
            )
            .to(self.device)
            .eval()
        )
        yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        no_id = self.tokenizer.convert_tokens_to_ids("no")
        with torch.no_grad():
            lm_w = self.model.get_output_embeddings().weight
            self.w_diff = (
                (lm_w[yes_id].float() - lm_w[no_id].float())
                .contiguous()
                .to(self.device)
            )

        self.pref = self.tokenizer.encode(self.SYSTEM_PREFIX, add_special_tokens=False)
        self.suff = self.tokenizer.encode(
            self.ASSISTANT_SUFFIX, add_special_tokens=False
        )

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
        import numpy as np
        import torch

        has_inst = (
            hasattr(inputs1, "dataset")
            and hasattr(inputs1.dataset, "features")
            and "instruction" in inputs1.dataset.features
        ) or (
            hasattr(inputs2, "dataset")
            and hasattr(inputs2.dataset, "features")
            and "instruction" in inputs2.dataset.features
        )
        t_name = getattr(task_metadata, "name", "") or ""
        raw_p = (
            getattr(task_metadata, "prompt", None) if self.use_metadata_prompt else None
        )
        meta_p = (
            raw_p.strip()
            if isinstance(raw_p, str) and raw_p.strip()
            else (
                raw_p.get("query", "").strip()
                if isinstance(raw_p, dict) and isinstance(raw_p.get("query"), str)
                else ""
            )
        )
        fb_inst = TASK_INSTRUCTIONS.get(t_name, meta_p or self.default_instruction)
        budget = self.max_length - len(self.pref) - len(self.suff)
        pad_id = int(self.tokenizer.pad_token_id)
        eff_bs = int(kwargs.get("batch_size") or self.batch_size)
        macro_chunk = max(eff_bs * 64, 4096)

        scores: list[np.ndarray] = []
        buf: list[str] = []

        # By default (`use_raw_query_column=False`), follows `Qwen3RerankerWrapper` in reading
        # `b["text"]` (where `mteb` appends `instruction` on InstructionReranking tasks).
        def _iter_queries() -> Iterator[tuple[str | None, str]]:
            for b in inputs1:
                if self.use_raw_query_column and "query" in b:
                    q_col = b["query"]
                else:
                    q_col = b["text"] if "text" in b else b["query"]
                ins = (
                    b["instruction"]
                    if (has_inst and "instruction" in b)
                    else [fb_inst] * len(q_col)
                )
                yield from zip(ins, q_col, strict=True)

        def _iter_passages() -> Iterator[str]:
            for b in inputs2:
                yield from b["text"]

        with torch.inference_mode():
            for (inst, q), d in zip(_iter_queries(), _iter_passages(), strict=True):
                use_i = inst if (inst is not None and str(inst)) else fb_inst
                buf.append(
                    f"<Instruct>: {use_i}{self.prompt_sep}<Query>: {q}{self.prompt_sep}<Document>: {d}"
                )
                if len(buf) >= macro_chunk:
                    scores.append(self._score_sorted_chunk(buf, budget, pad_id, eff_bs))
                    buf.clear()
            if buf:
                scores.append(self._score_sorted_chunk(buf, budget, pad_id, eff_bs))

        return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)

    def _score_sorted_chunk(
        self, texts: list[str], budget: int, pad_id: int, batch_size: int | None = None
    ) -> np.ndarray:
        import numpy as np
        import torch

        bs = batch_size or self.batch_size
        enc = self.tokenizer(
            texts,
            padding=False,
            truncation=True,
            max_length=budget,
            add_special_tokens=False,
        )["input_ids"]
        seqs = [self.pref + x + self.suff for x in enc]
        order = np.argsort([len(s) for s in seqs], kind="mergesort")
        out = np.empty(len(seqs), dtype=np.float32)
        for st in range(0, len(order), bs):
            idx = order[st : st + bs]
            batch_s = [seqs[i] for i in idx]
            max_l = max(len(s) for s in batch_s)
            ids = torch.full(
                (len(batch_s), max_l), pad_id, dtype=torch.long, device=self.device
            )
            mask = torch.zeros(
                (len(batch_s), max_l), dtype=torch.long, device=self.device
            )
            for r, s in enumerate(batch_s):
                ids[r, max_l - len(s) :] = torch.tensor(
                    s, dtype=torch.long, device=self.device
                )
                mask[r, max_l - len(s) :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
            h = (
                self.model.model(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=pos,
                    use_cache=False,
                )
                .last_hidden_state[:, -1, :]
                .float()
            )
            out[idx] = (h @ self.w_diff).cpu().numpy()
        return out


# Cross-lineage weight-space soup: 0.55 * DawnRank-0.6B-v5 (Yuanbao-Search/Yuanbao-Reranker-0.6B)
# + 0.45 * Qwen3-Reranker-0.6B derivative, evaluated under the primary `\n\n` template.
dawnrank_0_6b = ModelMeta(
    loader=DawnRankReranker,
    loader_kwargs={
        "fp_options": "bfloat16",
        "prompt_sep": "\n\n",
    },
    name="yingchen-ai/DawnRank-0.6B",
    model_type=["cross-encoder"],
    modalities=["text"],
    languages=DAWNRANK_LANGS,
    open_weights=True,
    revision="20fffc9d64880b5f84f6ba029d50368537ed294a",
    release_date="2026-12-03",
    n_parameters=595776512,
    n_embedding_parameters=155309056,
    memory_usage_mb=1136.0,
    max_tokens=2048,
    embed_dim=None,
    license="apache-2.0",
    reference="https://huggingface.co/yingchen-ai/DawnRank-0.6B",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=DAWNRANK_QWEN3_LINEAGE_TRAINING_DATA,
    adapted_from="Yuanbao-Search/Yuanbao-Reranker-0.6B",
    superseded_by=None,
    citation=None,
    contacts=["yingchen066"],
)

dawnrank_4b = ModelMeta(
    loader=DawnRankReranker,
    loader_kwargs={
        "fp_options": "bfloat16",
        "prompt_sep": "\n\n",
    },
    name="yingchen-ai/DawnRank-4B",
    model_type=["cross-encoder"],
    modalities=["text"],
    languages=DAWNRANK_LANGS,
    open_weights=True,
    revision="45fbd34d47b914f63f278eb305b07205da8a87de",
    release_date="2026-12-03",
    n_parameters=4021784576,
    n_embedding_parameters=388272640,
    memory_usage_mb=7671.0,
    max_tokens=2048,
    embed_dim=None,
    license="apache-2.0",
    reference="https://huggingface.co/yingchen-ai/DawnRank-4B",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=DAWNRANK_FINETUNE_TRAINING_DATA,
    adapted_from="Yuanbao-Search/Yuanbao-Reranker-4B",
    superseded_by=None,
    citation=None,
    contacts=["yingchen066"],
)
