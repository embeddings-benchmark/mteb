"""E2Rank listwise rerankers (https://github.com/Alibaba-NLP/E2Rank, arXiv:2510.22733).

The top candidates and the query form a pseudo query, and every candidate is scored by
cosine similarity between its document embedding and the pseudo query embedding. This
follows `src/eval.py` in the authors' repository and needs candidates in first-stage rank
order, e.g. from `task.convert_to_reranking(predictions_folder, top_k=100)`.
"""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.model_meta import ModelMeta

from .e5_instruct import E5_MISTRAL_TRAINING_DATA

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

# the checkpoints' tokenizers do not append it, and its hidden state is the embedding
_EOS_SUFFIX = "<|endoftext|>"
# the authors' src/eval.py uses one prompt for all datasets
_LISTWISE_PROMPT = (
    "Given a web search query and some relevant documents, rerank the documents that "
    "answer the query:\nDocuments:\n{documents}\nSearch Query: {query}"
)


def _token_cap(lengths: list[int], budget: int) -> int:
    """The largest per-document length such that the capped documents fit the budget."""
    for i, length in enumerate(sorted(lengths)):
        share = budget // (len(lengths) - i)
        if length > share:
            return share
        budget -= length
    return max(lengths)


class E2RankWrapper:
    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        *,
        max_seq_length: int = 8192,
        num_input_docs: int = 20,
        stride: int | None = None,
        max_doc_words: int = 1024,
        max_prompt_length: int = 32768,
        **kwargs: Any,
    ) -> None:
        """Load an E2Rank listwise reranker. The defaults follow the authors' evaluation.

        Args:
            model_name: Name of the model on the Hugging Face Hub.
            revision: Revision of the model.
            device: Device to run on. Selected automatically if None.
            max_seq_length: Maximum number of tokens of a document when it is embedded.
            num_input_docs: Number of candidates in one listwise prompt. This is also the
                window size if `stride` is set.
            stride: If None, one prompt is built from the top candidates and scores all of
                them. Otherwise a window slides from the bottom of the candidate list to
                the top by this step, reordering the documents in it.
            max_doc_words: Documents are cut to this number of words.
            max_prompt_length: Maximum number of tokens of the listwise prompt. Documents
                in a longer prompt are shortened to an equal share.
            **kwargs: Passed to `AutoModel.from_pretrained`.
        """
        import torch
        from sentence_transformers.util import get_device_name
        from transformers import AutoModel, AutoTokenizer

        self.device = device or get_device_name()
        self.max_seq_length = max_seq_length
        self.num_input_docs = num_input_docs
        self.stride = stride
        self.max_doc_words = max_doc_words
        self.max_prompt_length = max_prompt_length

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

    def _embed(
        self,
        texts: list[str],
        max_length: int,
        truncation_side: str = "right",
        suffix: str = "",
    ) -> torch.Tensor:
        import torch
        import torch.nn.functional as F

        self.tokenizer.truncation_side = truncation_side
        # the suffix is added after truncation, so that long texts keep it
        suffix_ids = self.tokenizer(suffix, add_special_tokens=False)["input_ids"]
        input_ids = self.tokenizer(
            texts, truncation=True, max_length=max_length - len(suffix_ids)
        )["input_ids"]
        encoded = self.tokenizer.pad(
            {"input_ids": [ids + suffix_ids for ids in input_ids]},
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
        mask = encoded["attention_mask"]
        if bool((mask[:, -1].sum() == mask.shape[0]).item()):
            pooled = hidden[:, -1]
        else:
            seq_lengths = mask.sum(dim=1) - 1
            row_idx = torch.arange(hidden.shape[0], device=hidden.device)
            pooled = hidden[row_idx, seq_lengths]
        return F.normalize(pooled.float(), p=2, dim=-1).cpu()

    def _format_prompt(self, query: str, documents: list[str]) -> str:
        listed = "\n".join(
            f"[{i}] {document}" for i, document in enumerate(documents, start=1)
        )
        content = _LISTWISE_PROMPT.format(documents=listed, query=query)
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _listwise_prompt(self, query: str, documents: list[str]) -> str:
        documents = documents[: self.num_input_docs]
        prompt = self._format_prompt(query, documents)
        excess = len(self.tokenizer(prompt)["input_ids"]) - self.max_prompt_length
        if excess <= 0:
            return prompt

        token_ids = self.tokenizer(documents, add_special_tokens=False)["input_ids"]
        lengths = [len(ids) for ids in token_ids]
        budget = sum(lengths)
        while excess > 0 and budget > 0:
            budget = max(budget - excess, 0)
            cap = _token_cap(lengths, budget)
            prompt = self._format_prompt(
                query, [self.tokenizer.decode(ids[:cap]) for ids in token_ids]
            )
            excess = len(self.tokenizer(prompt)["input_ids"]) - self.max_prompt_length
        return prompt

    def _score_with_prompt(
        self, query: str, documents: list[str], embeddings: torch.Tensor
    ) -> torch.Tensor:
        # truncating from the left keeps the query, if it alone does not fit
        query_embedding = self._embed(
            [self._listwise_prompt(query, documents)],
            self.max_prompt_length,
            truncation_side="left",
        )[0]
        return embeddings @ query_embedding

    def _sliding_window_scores(
        self,
        query: str,
        documents: list[str],
        embeddings: torch.Tensor,
        stride: int,
    ) -> list[float]:
        """Rerank window by window from the bottom up and score documents by rank."""
        order = list(range(len(documents)))
        positions = list(range(max(0, len(order) - self.num_input_docs), -1, -stride))
        if positions[-1] != 0:
            positions.append(0)

        for position in positions:
            window = order[position : position + self.num_input_docs]
            scores = self._score_with_prompt(
                query, [documents[i] for i in window], embeddings[window]
            )
            ranking = scores.argsort(descending=True, stable=True).tolist()
            order[position : position + len(window)] = [window[i] for i in ranking]

        # similarities from different prompts are not comparable, so score by rank
        rank_scores = [0.0] * len(order)
        for rank, index in enumerate(order):
            rank_scores[index] = float(len(order) - rank)
        return rank_scores

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        show_progress_bar: bool = True,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> Array:
        import torch

        queries = [
            (key, text)
            for batch in inputs1
            for key, text in zip(
                batch.get("id", batch["text"]), batch["text"], strict=True
            )
        ]
        documents = [
            " ".join(text.split()[: self.max_doc_words])
            for batch in inputs2
            for text in batch["text"]
        ]
        # the pairs of one query are contiguous
        groups = [
            list(group)
            for _, group in groupby(
                zip(queries, documents, strict=True), key=lambda pair: pair[0][0]
            )
        ]

        scores: list[float] = []
        for group in tqdm(groups, disable=not show_progress_bar):
            query = group[0][0][1]
            candidates = [document for _, document in group]
            document_embeddings = torch.cat(
                [
                    self._embed(
                        candidates[start : start + batch_size],
                        self.max_seq_length,
                        suffix=_EOS_SUFFIX,
                    )
                    for start in range(0, len(candidates), batch_size)
                ]
            )
            if self.stride is None:
                scores.extend(
                    self._score_with_prompt(
                        query, candidates, document_embeddings
                    ).tolist()
                )
            else:
                scores.extend(
                    self._sliding_window_scores(
                        query, candidates, document_embeddings, self.stride
                    )
                )
        return np.asarray(scores)


_E2RANK_CITATION = """@inproceedings{liu_e2rank_2025,
  author = {Liu, Qi and Zhang, Yanzhao and Li, Mingxin and Long, Dingkun and Xie, Pengjun and Mao, Jiaxin},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/2026.emnlp-main.2171},
  pages = {49363–49385},
  publisher = {Association for Computational Linguistics},
  title = {E2Rank: Unifying Text Embedding and Listwise Reranking for Effective and Efficient Search},
  url = {https://doi.org/10.18653/2026.emnlp-main.2171},
  year = {2026},
}"""

# Training data is listed in appendix A of arXiv:2510.22733
_E2RANK_TRAINING_DATA = E5_MISTRAL_TRAINING_DATA | {
    # stage I: the public portion of the E5 mixture
    "AllNLI",
    "DuRetrieval",
    "QuoraRetrieval",
    "T2Retrieval",
    "T2Reranking",
    # stage II additionally uses cMedQAv2 and Chinese mMARCO
    "CmedqaRetrieval",
    "CMedQAv2-reranking",
    "MMarcoRetrieval",
    "MMarcoReranking",
}

e2rank_0_6b = ModelMeta(
    loader=E2RankWrapper,
    name="Alibaba-NLP/E2Rank-0.6B",
    model_type=["cross-encoder"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    revision="7c82f7c8a74f14edcb5668ebe928d6865874afd5",
    release_date="2025-10-24",
    n_parameters=596_049_920,
    n_embedding_parameters=155_582_464,
    memory_usage_mb=1137,
    embed_dim=None,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-0.6B",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data="https://huggingface.co/datasets/Alibaba-NLP/E2Rank_ranking_datasets",
    training_datasets=_E2RANK_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-0.6B",
    citation=_E2RANK_CITATION,
)

e2rank_4b = ModelMeta(
    loader=E2RankWrapper,
    name="Alibaba-NLP/E2Rank-4B",
    model_type=["cross-encoder"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    revision="a391c990dc87ec26d3d664ed9a2fe67e98e75e61",
    release_date="2025-10-24",
    n_parameters=4_022_468_096,
    n_embedding_parameters=388_956_160,
    memory_usage_mb=7672,
    embed_dim=None,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-4B",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data="https://huggingface.co/datasets/Alibaba-NLP/E2Rank_ranking_datasets",
    training_datasets=_E2RANK_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-4B",
    citation=_E2RANK_CITATION,
)

e2rank_8b = ModelMeta(
    loader=E2RankWrapper,
    name="Alibaba-NLP/E2Rank-8B",
    model_type=["cross-encoder"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    revision="b1801330d5b0051ce0357e2a6c534917b1775fe4",
    release_date="2025-10-24",
    n_parameters=7_568_405_504,
    n_embedding_parameters=622_329_856,
    memory_usage_mb=14436,
    embed_dim=None,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Alibaba-NLP/E2Rank-8B",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/Alibaba-NLP/E2Rank",
    public_training_data="https://huggingface.co/datasets/Alibaba-NLP/E2Rank_ranking_datasets",
    training_datasets=_E2RANK_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-8B",
    citation=_E2RANK_CITATION,
)
