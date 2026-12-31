# SPDX-License-Identifier: Apache-2.0
# This license covers this MTEB implementation. The separately downloaded
# PlatonicGram weights retain their upstream MITNC-1.0 license.

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.model_meta import ModelMeta
from mteb.types import PromptType

if TYPE_CHECKING:
    from mteb.types import (
        CorpusDatasetType,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

_E5 = "intfloat/multilingual-e5-small"
_E5_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"


def _unit(x: np.ndarray) -> np.ndarray:
    return np.asarray(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10))


class PlatonicGramSentenceMax:
    """Exact sentence-level late interaction with a shared E5 residual projection."""

    mteb_model_meta: ModelMeta

    def __init__(self, model_name: str, revision: str, **kwargs: Any) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(_E5, revision=_E5_REVISION)
        self.encoder = (
            AutoModel.from_pretrained(_E5, revision=_E5_REVISION, use_safetensors=True)
            .to(device="cpu", dtype=torch.float32)
            .eval()
        )
        path = hf_hub_download(model_name, filename="adapter.npz", revision=revision)
        with np.load(path, allow_pickle=False) as archive:
            self.mu = archive["mu"]
            self.w = archive["W"]
        self.vectors: dict[str, np.ndarray] = {}
        self.documents: dict[str, np.ndarray] = {}

    def _sentences(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        import torch

        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
        counts = Counter(s.strip() for s in parts if s.strip())
        if not counts:
            counts[text] = 1
        pending = [s for s in counts if s not in self.vectors]
        # The adapter uses the query prefix on both sides of the comparison.
        with torch.inference_mode():
            for i in range(0, len(pending), 12):
                sentences = pending[i : i + 12]
                encoded = self.tokenizer(
                    ["query: " + s for s in sentences],
                    truncation=True,
                    max_length=512,
                    padding=True,
                    return_tensors="pt",
                )
                mask = encoded["attention_mask"]
                hidden = self.encoder(**encoded).last_hidden_state
                pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(
                    1, keepdim=True
                )
                batch = torch.nn.functional.normalize(pooled, dim=1).numpy()
                for key, row in zip(sentences, batch, strict=True):
                    self.vectors[key] = row.copy()
        x = np.stack([self.vectors[s] for s in counts])
        if len(self.vectors) > 32_768:
            self.vectors.clear()
        return _unit(x + _unit(x + (x - self.mu) @ self.w)), np.array(
            list(counts.values())
        )

    def index(self, corpus: CorpusDatasetType, **kwargs: Any) -> None:
        """Keep one vector for each distinct sentence of each document."""
        from mteb._create_dataloaders import _retrieval_texts

        self.documents.clear()
        self.vectors.clear()
        texts = _retrieval_texts(corpus, PromptType.document)
        for doc_id, text in zip(corpus["id"], texts, strict=True):
            self.documents[doc_id] = self._sentences(text)[0]

    def search(
        self,
        queries: QueryDatasetType,
        *,
        top_k: int,
        top_ranked: TopRankedDocumentsType | None = None,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Sum sentence-level maxima over the corpus or the given candidates."""
        from mteb._create_dataloaders import _retrieval_texts

        result: RetrievalOutputType = {}
        corpus_ids = list(self.documents)
        texts = _retrieval_texts(queries, PromptType.query)
        for key, text in zip(queries["id"], texts, strict=True):
            rows, counts = self._sentences(text)
            candidates = corpus_ids if top_ranked is None else top_ranked[key]
            scores = np.array(
                [
                    counts @ (rows @ self.documents[doc].T).max(axis=1)
                    for doc in candidates
                ]
            )
            order = np.argsort(-scores, kind="stable")[:top_k]
            result[key] = {candidates[j]: float(scores[j]) for j in order}
        return result


platonicgram_sentencemax = ModelMeta(
    loader=PlatonicGramSentenceMax,
    name="vyacheslav114514/PlatonicGram-SentenceMax-Dense-v1",
    revision="fc69c4307ea0611cea433d2ed93522add1385440",
    release_date="2026-12-27",
    languages=["eng-Latn"],
    n_parameters=117_801_600,
    n_embedding_parameters=96_014_208,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=384,
    license="https://huggingface.co/vyacheslav114514/PlatonicGram-SentenceMax-Dense-v1/blob/fc69c4307ea0611cea433d2ed93522add1385440/LICENSE",
    open_weights=True,
    public_training_code="https://huggingface.co/vyacheslav114514/PlatonicGram-SentenceMax-Dense-v1/blob/fc69c4307ea0611cea433d2ed93522add1385440/pg_dense_train.py",
    public_training_data="https://huggingface.co/vyacheslav114514/PlatonicGram-SentenceMax-Dense-v1#training-and-inputs",
    framework=["NumPy", "PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/vyacheslav114514/PlatonicGram-SentenceMax-Dense-v1",
    similarity_fn_name="MaxSim",
    use_instructions=True,
    training_datasets=set(),
    contacts=["ShiminLee"],
    adapted_from=_E5,
    model_type=["late-interaction"],
)
