"""Exact FP32 dot-product retrieval for a 32K Nemotron BF16 experiment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import SentenceTransformerEncoderWrapper
    from mteb.models.model_meta import ModelMeta
    from mteb.types import CorpusDatasetType, QueryDatasetType, RetrievalOutputType


PROFILE = "bf16-32k-dot-top20-v1"


class Nemotron32KSearch:
    """Search arbitrary text with the published Nemotron weights and return up to 20 hits."""

    @property
    def mteb_model_meta(self) -> ModelMeta:
        """Metadata for the dot-product experiment."""
        return self._metadata

    @mteb_model_meta.setter
    def mteb_model_meta(self, value: ModelMeta) -> None:
        from mteb.models.model_meta import ScoringFunction

        self._metadata = value.model_copy(
            update={"similarity_fn_name": ScoringFunction.DOT_PRODUCT}
        )

    def __init__(self, name: str, revision: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device or "cpu"
        tokenizer = AutoTokenizer.from_pretrained(
            name, revision=revision, padding_side="left"
        )
        if tokenizer is None:
            raise ValueError("This profile requires a tokenizer.")
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModel.from_pretrained(
                name,
                revision=revision,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        if self.model.config.is_causal:
            raise ValueError(
                "This profile requires the bidirectional Nemotron encoder."
            )
        self.doc_ids: list[str] = []
        self.doc_vectors: np.ndarray | None = None

    def _encode_batch(self, texts: list[str], limit: int) -> np.ndarray:
        import torch

        inputs = self.tokenizer(
            texts, truncation=True, max_length=limit, padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False).last_hidden_state
            mask = inputs["attention_mask"]
            pooled = (
                hidden.masked_fill(~mask[..., None].bool(), 0.0).sum(1)
                / mask.sum(1)[:, None]
            )
            return (
                torch.nn.functional.normalize(pooled, p=2, dim=-1).float().cpu().numpy()
            )

    def _encode_queries(self, texts: list[str]) -> np.ndarray:
        import numpy as np

        vectors = []
        for start in range(0, len(texts), 4):
            group = texts[start : start + 4]
            short = [
                len(ids) <= 512
                for ids in self.tokenizer(group, truncation=False, verbose=False)[
                    "input_ids"
                ]
            ]
            short_pass = self._encode_batch(group, 512) if any(short) else None
            for i, is_short in enumerate(short):
                if is_short and short_pass is not None:
                    vectors.append(short_pass[i])
                else:
                    vectors.append(self._encode_batch([group[i]], 32768)[0])
        return np.stack(vectors)

    def index(
        self, corpus: CorpusDatasetType, *, task_metadata: TaskMetadata, **kwargs: Any
    ) -> None:
        """Encode one passage at a time with the 32K limit."""
        import numpy as np

        rows = list(corpus)
        self.doc_ids = [str(row["id"]) for row in rows]
        if len(self.doc_ids) != len(set(self.doc_ids)):
            raise ValueError("Duplicate document ID.")
        vectors = []
        for row in rows:
            text = ((row.get("title") or "") + " " + row["text"]).strip()
            vectors.append(self._encode_batch(["passage: " + text], 32768)[0])
        self.doc_vectors = np.stack(vectors) if vectors else None

    def search(
        self,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        top_k: int,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Return up to twenty documents in exact dot-product order."""
        from mteb._create_dataloaders import _convert_conv_history_to_query

        rows = list(queries)
        query_ids = [str(row["id"]) for row in rows]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Duplicate query ID.")
        if not rows or self.doc_vectors is None or top_k < 1:
            return {qid: {} for qid in query_ids}
        vectors = self._encode_queries(
            [
                "query: "
                + (
                    row["text"]
                    if isinstance(row["text"], str)
                    else str(_convert_conv_history_to_query(row)["text"])
                )
                for row in rows
            ]
        )
        scores = vectors @ self.doc_vectors.T
        output: RetrievalOutputType = {}
        for qid, values in zip(query_ids, scores, strict=True):
            order = sorted(
                range(len(self.doc_ids)),
                key=lambda j: (-float(values[j]), self.doc_ids[j]),
            )[:20]
            output[qid] = {
                self.doc_ids[j]: len(order) - rank
                for rank, j in enumerate(order[:top_k])
            }
        return output


def load_nemotron_embedding(
    model: str,
    revision: str,
    *,
    retrieval_profile: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> SentenceTransformerEncoderWrapper | Nemotron32KSearch:
    """Keep the registered encoder as the default, and expose the 32K search experiment."""
    if retrieval_profile is None:
        from mteb.models import SentenceTransformerEncoderWrapper

        return SentenceTransformerEncoderWrapper(
            model, revision=revision, device=device, **kwargs
        )
    if retrieval_profile != PROFILE:
        raise ValueError(f"Unknown Nemotron retrieval profile {retrieval_profile!r}")
    if kwargs not in (
        {},
        {"processor_kwargs": {"model_max_length": 4096}},
        {"processor_kwargs": {"model_max_length": 32768}},
    ):
        raise ValueError(f"Unsupported arguments for {PROFILE}: {sorted(kwargs)}")
    return Nemotron32KSearch(model, revision, device)
