from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.model_implementations.qwen3_models import QWEN3_TASK_PROMPTS
from mteb.models.model_meta import ModelMeta
from mteb.types import OutputDType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


# The other retrieval and reranking tasks of the authors' evaluation, in their wording. They are not part of
# QWEN3_TASK_PROMPTS, because results of Qwen3-Embedding with the instruction of mteb exist for some of them.
# https://github.com/QwenLM/Qwen3-Embedding/blob/44548aa5f0a0aed1c76d64e19afe47727a325b8f/evaluation/task_prompts.json
QWEN3_RERANKER_TASK_PROMPTS = {
    **QWEN3_TASK_PROMPTS,
    **dict.fromkeys(
        [
            "AlloprofRetrieval",
            "BSARDRetrieval",
            "MintakaRetrieval",
            "SyntecReranking",
            "SyntecRetrieval",
            "XPQARetrieval",
        ],
        "Given a question, retrieve passages that answer the question",
    ),
    "ArguAna-PL": "Given a claim, find documents that refute the claim",
    "DBPedia-PL": "Given a query, retrieve relevant entity descriptions from DBPedia",
    "FiQA-PL": "Given a financial question, retrieve user replies that best answer the question",
    "HotpotQA-PL": "Given a multi-hop question, retrieve documents that can help answer the question",
    "MSMARCO-PL": "Given a web search query, retrieve relevant passages that answer the query",
    "NFCorpus-PL": "Given a question, retrieve relevant documents that best answer the question",
    "NQ-PL": "Given a question, retrieve Wikipedia passages that answer the question",
    "Quora-PL": "Given a question, retrieve questions that are semantically equivalent to the given question",
    "RiaNewsRetrieval": "Given a headline, retrieval relevant articles",
    "SCIDOCS-PL": "Given a scientific paper title, retrieve paper abstracts that are cited by the given paper",
    "SciFact-PL": "Given a scientific claim, retrieve documents that support or refute the claim",
    "TRECCOVID-PL": "Given a query on COVID-19, retrieve documents that answer the query",
}


class Qwen3RerankerWrapper:
    """Wrapper for Qwen3 Reranker models.

    Reference implementation https://github.com/QwenLM/Qwen3-Embedding/blob/44548aa5f0a0aed1c76d64e19afe47727a325b8f/examples/qwen3_reranker_transformers.py
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str | None = None,
        max_length: int = 8192,
        **kwargs: Any,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, padding_side="left"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length

        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
        self.model.to(self.device)
        self.model.eval()

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        output_embeddings = self.model.get_output_embeddings()
        if output_embeddings is None:
            msg = f"Model {model_name_or_path!r} does not expose output embeddings."
            raise ValueError(msg)
        lm_weight = output_embeddings.weight.detach()
        self.diff_head = (
            lm_weight[self.token_true_id].float()
            - lm_weight[self.token_false_id].float()
        ).contiguous()
        lm_bias = getattr(output_embeddings, "bias", None)
        self.diff_bias = (
            (
                lm_bias.detach()[self.token_true_id].float()
                - lm_bias.detach()[self.token_false_id].float()
            )
            if lm_bias is not None
            else None
        )

        self.prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements "
            "based on the Query and the Instruct provided. Note that the answer can "
            'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        )
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(
            self.prefix, add_special_tokens=False
        )
        self.suffix_tokens = self.tokenizer.encode(
            self.suffix, add_special_tokens=False
        )

    @staticmethod
    def format_instruction(instruction: str | None, query: str, doc: str) -> str:
        if instruction is None:
            instruction = "Given the user query, retrieval the relevant passages"
        return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"

    @staticmethod
    def get_task_instruction(task_metadata: TaskMetadata) -> str | None:
        # the authors' evaluation sets the instruction per task
        # https://github.com/QwenLM/Qwen3-Embedding/blob/44548aa5f0a0aed1c76d64e19afe47727a325b8f/evaluation/run_mteb_reranking.py
        prompt = QWEN3_RERANKER_TASK_PROMPTS.get(
            task_metadata.name, task_metadata.prompt
        )
        if isinstance(prompt, dict):
            prompt = prompt.get("query")
        return prompt or None

    def process_inputs(self, pairs: list[str]) -> dict:
        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length
            - len(self.prefix_tokens)
            - len(self.suffix_tokens),
        )
        for i, ele in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = self.prefix_tokens + ele + self.suffix_tokens
        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
        )
        for key in inputs:
            inputs[key] = inputs[key].to(self.device)
        return inputs

    def compute_logits(self, inputs: dict[str, Any]) -> list[float]:
        import torch

        model_inputs = dict(inputs)
        if (
            model_inputs.get("position_ids") is None
            and model_inputs.get("attention_mask") is not None
            and model_inputs["attention_mask"].ndim == 2
        ):
            model_inputs["position_ids"] = (
                model_inputs["attention_mask"].long().cumsum(dim=-1) - 1
            ).clamp(min=0)
        if model_inputs.get("use_cache") is None:
            model_inputs["use_cache"] = False

        with torch.no_grad():
            last_hidden = (
                self.model.base_model(**model_inputs)
                .last_hidden_state[:, -1, :]
                .float()
            )
            margin = (last_hidden * self.diff_head.to(last_hidden.device)).sum(dim=-1)
            if self.diff_bias is not None:
                margin += self.diff_bias.to(last_hidden.device)
            return torch.sigmoid(margin.cpu().double()).tolist()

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
        import torch

        with torch.inference_mode():
            queries = [
                text for batch in inputs1 for text in batch.get("query", batch["text"])
            ]
            instructions = None
            if "instruction" in inputs1.dataset.features:
                instructions = [
                    text for batch in inputs1 for text in batch["instruction"]
                ]
            passages = [text for batch in inputs2 for text in batch["text"]]

            all_scores = []
            for i in tqdm(
                range(0, len(queries), batch_size),
                disable=not show_progress_bar,
                desc="Computing relevance scores",
            ):
                batch_queries = queries[i : i + batch_size]
                batch_passages = passages[i : i + batch_size]
                batch_instructions = (
                    instructions[i : i + batch_size]
                    if instructions is not None
                    else [self.get_task_instruction(task_metadata)] * len(batch_queries)
                )

                pairs = [
                    self.format_instruction(instr, query, doc)
                    for instr, query, doc in zip(
                        batch_instructions, batch_queries, batch_passages, strict=True
                    )
                ]

                inputs = self.process_inputs(pairs)
                scores = self.compute_logits(inputs)
                all_scores.extend(scores)

            return np.array(all_scores)


qwen3_reranker_training_data = {
    # source: https://arxiv.org/pdf/2506.05176
    "MIRACLReranking",
    "DuRetrieval",
    "MrTidyRetrieval",
    "T2Reranking",
    "MSMARCO",
    "NQ",
    "HotpotQA",
    "CodeSearchNet",
    "MultiLongDocRetrieval",
    # "NLI",
    # "simclue",
    # "multi-cpr",
    # + synthetic data
}

QWEN3_CITATION = """@article{zhang_qwen3_2025,
  title={Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models},
  author={Zhang, Yanzhao and Li, Mingxin and Long, Dingkun and Zhang, Xin and Lin, Huan and Yang, Baosong and Xie, Pengjun and Yang, An and Liu, Dayiheng and Lin, Junyang and Huang, Fei and Zhou, Jingren},
  journal={arXiv preprint arXiv:2506.05176},
  year={2025}
}"""


qwen3_reranker_0_6b = ModelMeta(
    loader=Qwen3RerankerWrapper,
    loader_kwargs=dict(
        dtype=OutputDType.BF16,
    ),
    name="Qwen/Qwen3-Reranker-0.6B",
    revision="6e9e69830b95c52b5fd889b7690dda3329508de3",
    release_date="2025-05-29",
    languages=None,
    n_parameters=595776512,
    n_embedding_parameters=155309056,
    memory_usage_mb=1136.0,
    max_tokens=40960,
    embed_dim=1024,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/Qwen/Qwen3-Reranker-0.6B",
    similarity_fn_name=None,
    use_instructions=True,
    training_datasets=qwen3_reranker_training_data,
    adapted_from=None,
    superseded_by=None,
    modalities=["text"],
    model_type=["cross-encoder"],
    citation=QWEN3_CITATION,
    contacts=None,
)

qwen3_reranker_4b = ModelMeta(
    loader=Qwen3RerankerWrapper,
    loader_kwargs=dict(
        dtype=OutputDType.BF16,
    ),
    name="Qwen/Qwen3-Reranker-4B",
    revision="f16fc5d5d2b9b1d0db8280929242745d79794ef5",
    release_date="2025-06-03",
    languages=None,
    n_parameters=4021784576,
    n_embedding_parameters=388272640,
    memory_usage_mb=7671.0,
    max_tokens=40960,
    embed_dim=2560,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/Qwen/Qwen3-Reranker-4B",
    similarity_fn_name=None,
    use_instructions=True,
    training_datasets=qwen3_reranker_training_data,
    adapted_from=None,
    superseded_by=None,
    modalities=["text"],
    model_type=["cross-encoder"],
    citation=QWEN3_CITATION,
    contacts=None,
)

qwen3_reranker_8b = ModelMeta(
    loader=Qwen3RerankerWrapper,
    loader_kwargs=dict(
        dtype=OutputDType.BF16,
    ),
    name="Qwen/Qwen3-Reranker-8B",
    revision="5fa94080caafeaa45a15d11f969d7978e087a3db",
    release_date="2025-05-29",
    languages=None,
    n_parameters=8188548096,
    n_embedding_parameters=621236224,
    memory_usage_mb=15618.0,
    max_tokens=40960,
    embed_dim=4096,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/Qwen/Qwen3-Reranker-8B",
    similarity_fn_name=None,
    use_instructions=True,
    training_datasets=qwen3_reranker_training_data,
    adapted_from=None,
    superseded_by=None,
    modalities=["text"],
    model_type=["cross-encoder"],
    citation=QWEN3_CITATION,
    contacts=None,
)
