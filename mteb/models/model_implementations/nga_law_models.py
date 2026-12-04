"""Reproducible R70 task-routed embedding encoder (no test labels used)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    import numpy as np
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

PROMPTS = {
    "query": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
    "document": " ",
    "AILACasedocs-query": "Instruct: Given a legal case scenario, retrieve the most relevant case documents\nQuery:",
    "AILAStatutes-query": "Instruct: Given a legal scenario, retrieve the most relevant statute documents\nQuery:",
    "GerDaLIRSmall-query": "Instruct: Given a passage from a German court decision, retrieve the legal case documents cited by that passage.\nQuery: ",
    "LeCaRDv2-query": "Instruct: Retrieve text based on user query.\nQuery:",
    "LegalBenchConsumerContractsQA-query": "Instruct: Retrieve text based on user query.\nQuery:",
    "LegalBenchCorporateLobbying-query": "Instruct: Retrieve text based on user query.\nQuery:",
    "LegalQuAD-query": "Instruct: Given a legal question, retrieve relevant legal documents that answer the question\nQuery:",
    "LegalSummarization-query": "Instruct: Given a query, retrieve relevant legal documents for summarization\nQuery:",
}


def _instruction_template(instruction: str, prompt_type: PromptType | None) -> str:
    # The released document prefix is exactly one space for every task.
    return " " if prompt_type == PromptType.document else instruction


class NGALawEncoder(InstructSentenceTransformerModel):
    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        import numpy as np
        from huggingface_hub import hf_hub_download

        super().__init__(
            model_name,
            revision=revision,
            device=device,
            instruction_template=_instruction_template,
            prompts_dict={
                key.removesuffix("-query"): value for key, value in PROMPTS.items()
            },
            max_seq_length=32768,
            model_kwargs={"torch_dtype": "bfloat16"},
            **kwargs,
        )
        self.adapters = {}
        for name in ("gerda_query", "gerda_symmetric", "lecard_symmetric"):
            path = hf_hub_download(
                model_name, f"adapters/{name}.npz", revision=revision
            )
            with np.load(path, allow_pickle=False) as weights:
                self.adapters[name] = (
                    weights["down"].astype(np.float32),
                    weights["up"].astype(np.float32),
                )

    def _adapt(self, values: Array, name: str) -> np.ndarray:
        import numpy as np

        down, up = self.adapters[name]
        values = np.asarray(values, dtype=np.float32)
        values = values + (values @ down) @ up  # noqa: PLR6104
        return values / np.linalg.norm(values, axis=1, keepdims=True).clip(min=1e-12)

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

        result = super().encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )
        if isinstance(result, torch.Tensor):
            result = result.cpu().detach().float()
        if task_metadata.name == "LeCaRDv2":
            return self._adapt(result, "lecard_symmetric")
        if task_metadata.name == "GerDaLIRSmall":
            if "query" in str(prompt_type).lower():
                result = self._adapt(result, "gerda_query")
            return self._adapt(result, "gerda_symmetric")
        return result


nga_law_r70 = ModelMeta(
    name="NGA-KR/law-embed-0.6b-r70",
    revision="e36d2b0b22d9502a55ef9059820975dbd1c9d65d",
    loader=NGALawEncoder,
    release_date="2026-10-27",
    languages=["eng-Latn", "deu-Latn", "zho-Hans"],
    n_parameters=595_874_816,
    n_embedding_parameters=155_309_056,
    memory_usage_mb=1137,
    embed_dim=1024,
    max_tokens=32768,
    license="apache-2.0",
    open_weights=True,
    use_instructions=True,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    reference="https://huggingface.co/NGA-KR/law-embed-0.6b-r70",
    similarity_fn_name="cosine",
    training_datasets={"GerDaLIRSmall", "LeCaRDv2"},
    adapted_from="litillabs/litil-embed-0.6b",
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.BF16,
    public_training_code="https://huggingface.co/NGA-KR/law-embed-0.6b-r70/tree/main",
    public_training_data=None,
)
