from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

from .jasper_models import Jasper_Token_Compression_600M

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput


class StaticExpertsModel(AbsEncoder):
    """Static Experts: one static embedding table per task type.

    A text is the L2-normalised mean of the rows of its tokens. The type of the task selects the table, and for the
    task types that have a query and a document table the prompt type selects between the two. No instruction text
    is added to the input. Which table a task type reads is stated in the `config.json` of the model repository,
    see https://huggingface.co/jsanzolac/static-experts#which-table-to-use.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        import tiktoken
        from huggingface_hub import hf_hub_download

        self.model_name = model_name
        self.revision = revision
        config_path = hf_hub_download(model_name, "config.json", revision=revision)
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.tokenizer = tiktoken.get_encoding(self.config["tokenizer"])
        self._tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _table_name(self, task_type: str, prompt_type: PromptType | None) -> str:
        default = self.config["default_table"].removesuffix(".safetensors")
        table = self.config["task_types"].get(task_type, default)
        if isinstance(table, dict):
            role = (
                "query"
                if prompt_type == PromptType.query
                else self.config["default_role"]
            )
            return table[role]
        return table

    def _table(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._tables:
            from huggingface_hub import hf_hub_download
            from safetensors.numpy import load_file

            tensors = load_file(
                hf_hub_download(
                    self.model_name, f"{name}.safetensors", revision=self.revision
                )
            )
            # the row of every token id of the tokenizer, -1 for a token that has no row
            row_of = np.full(self.tokenizer.n_vocab, -1, dtype=np.int64)
            row_of[tensors["token_ids"]] = np.arange(len(tensors["token_ids"]))
            self._tables[name] = (tensors["embeddings"], row_of)
        return self._tables[name]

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
        table, row_of = self._table(self._table_name(task_metadata.type, prompt_type))
        max_tokens = self.config["max_tokens"]
        embeddings = []
        for batch in inputs:
            vectors = np.zeros((len(batch["text"]), table.shape[1]), dtype=np.float32)
            token_ids = self.tokenizer.encode_ordinary_batch(batch["text"])
            for i, ids in enumerate(token_ids):
                rows = row_of[ids]
                # tokens without a row are dropped before the text is cut to max_tokens
                rows = rows[rows >= 0][:max_tokens]
                if len(rows) > 0:
                    vector = table[rows].mean(axis=0)
                    vectors[i] = vector / np.linalg.norm(vector)
            embeddings.append(vectors)
        return np.concatenate(embeddings)


# Texts of these datasets are in the training data of the model itself. The data of the teacher is added to them.
_STATIC_EXPERTS_TRAINING_DATA = {
    "AmazonPolarityClassification",  # fancyzhx/amazon_polarity, train split
    "YahooAnswersTopicsClassification",  # sentence-transformers/yahoo-answers
    "MSMARCO",  # sentence-transformers/msmarco-corpus, passages and train queries
    "NQ",  # sentence-transformers/natural-questions, train split
    "QuoraRetrieval",  # sentence-transformers/quora-duplicates
    "XNLI",  # nyu-mll/multi_nli, train split
    "BillSumUS",  # FiscalNote/billsum, train split
    "BillSumCA",
    # the GloVe table the model starts from is trained on the English Wikipedia dump of 2023-11-01
    "WikipediaRetrievalMultilingual",
    "WikipediaRerankingMultilingual",
} | (Jasper_Token_Compression_600M.training_datasets or set())  # distilled


static_experts_r64 = ModelMeta(
    loader=StaticExpertsModel,
    name="jsanzolac/static-experts-r64",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="043d4cf73ca406abb321d40924fcc84db9addde0",
    release_date="2026-12-11",
    n_parameters=198_578_400,
    n_embedding_parameters=198_578_400,
    memory_usage_mb=758,
    max_tokens=512,
    embed_dim=300,
    license="mit",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["NumPy", "safetensors"],
    reference="https://huggingface.co/jsanzolac/static-experts",
    use_instructions=False,
    adapted_from="infgrad/Jasper-Token-Compression-600M",
    superseded_by=None,
    training_datasets=_STATIC_EXPERTS_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["tiktoken>=0.8.0"],
)

static_experts_r128 = ModelMeta(
    loader=StaticExpertsModel,
    name="jsanzolac/static-experts-r128",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="6ade620e36ae2914e5bdeaa537e757188647a90b",
    release_date="2026-12-11",
    n_parameters=198_578_400,
    n_embedding_parameters=198_578_400,
    memory_usage_mb=758,
    max_tokens=512,
    embed_dim=300,
    license="mit",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["NumPy", "safetensors"],
    reference="https://huggingface.co/jsanzolac/static-experts",
    use_instructions=False,
    adapted_from="infgrad/Jasper-Token-Compression-600M",
    superseded_by=None,
    training_datasets=_STATIC_EXPERTS_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["tiktoken>=0.8.0"],
)

static_experts_r300 = ModelMeta(
    loader=StaticExpertsModel,
    name="jsanzolac/static-experts-r300",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="f2ffa03f5ad3d25d018370eb9e41d56f807ff146",
    release_date="2026-12-11",
    n_parameters=198_578_400,
    n_embedding_parameters=198_578_400,
    memory_usage_mb=758,
    max_tokens=512,
    embed_dim=300,
    license="mit",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["NumPy", "safetensors"],
    reference="https://huggingface.co/jsanzolac/static-experts",
    use_instructions=False,
    adapted_from="infgrad/Jasper-Token-Compression-600M",
    superseded_by=None,
    training_datasets=_STATIC_EXPERTS_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["tiktoken>=0.8.0"],
)
