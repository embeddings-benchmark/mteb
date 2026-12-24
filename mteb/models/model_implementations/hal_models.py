from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _fnv1a(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & _MASK64
    return h


def _mix64(x: int) -> int:
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _extract_words(raw: bytes) -> list[bytes]:
    words: list[bytes] = []
    cur = bytearray()
    i, n = 0, len(raw)
    while i < n:
        b = raw[i]
        if b == 60:  # '<' strip HTML tags
            if cur:
                words.append(bytes(cur))
                cur.clear()
            while i < n and raw[i] != 62:  # '>'
                i += 1
            i += 1
            continue
        if (
            (48 <= b <= 57)
            or (65 <= b <= 90)
            or (97 <= b <= 122)
            or b == 39
            or b >= 0x80
        ):
            cur.append(b + 32 if 65 <= b <= 90 else b)
        elif cur:
            words.append(bytes(cur))
            cur.clear()
        i += 1
    if cur:
        words.append(bytes(cur))
    return words


def _extract_features(
    text: str, buckets: tuple[int, int, int, int, int]
) -> Counter[int]:
    h1, h2, h3, h4, hc = buckets
    o2 = h1
    o3 = o2 + h2
    o4 = o3 + h3
    oc = o4 + h4
    counts: Counter[int] = Counter()
    wh: list[int] = []

    for w in _extract_words(text.encode("utf-8")):
        h = _fnv1a(w)
        wh.append(h)
        counts[h & (h1 - 1)] += 1
        if 3 <= len(w) <= 48:
            pad = b"\x01" + w + b"\x01"
            for k in (3, 4, 5):
                for p in range(len(pad) - k + 1):
                    counts[oc + (_fnv1a(pad[p : p + k]) & (hc - 1))] += 1

    for i in range(len(wh) - 1):
        h = _mix64(((wh[i] * 0x9E3779B97F4A7C15) & _MASK64) ^ wh[i + 1])
        counts[o2 + (h & (h2 - 1))] += 1
    for i in range(len(wh) - 2):
        h = _mix64(
            ((wh[i] * 0x9E3779B97F4A7C15) & _MASK64)
            ^ ((wh[i + 1] * 0xBF58476D1CE4E5B9) & _MASK64)
            ^ wh[i + 2]
        )
        counts[o3 + (h & (h3 - 1))] += 1
    for i in range(len(wh) - 3):
        h = _mix64(
            ((wh[i] * 0x9E3779B97F4A7C15) & _MASK64)
            ^ ((wh[i + 1] * 0xBF58476D1CE4E5B9) & _MASK64)
            ^ ((wh[i + 2] * 0x94D049BB133111EB) & _MASK64)
            ^ wh[i + 3]
        )
        counts[o4 + (h & (h4 - 1))] += 1
    return counts


class HALModel(AbsEncoder):
    """Hashed Additive Lookup (HAL) tokenizer-free static embedding model.

    Hashes UTF-8 word 1-4-grams and word-bounded byte 3-5-grams into fixed
    power-of-two bucket tables, weights active buckets with L2-normalized
    sublinear TF * learned IDF, accumulates int8-quantized rows scaled by
    per-row factors, adds `mean_offset`, and L2-normalizes the output.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file

        self.model_name = model_name
        self.revision = revision

        config_path = hf_hub_download(model_name, "config.json", revision=revision)
        weights_path = hf_hub_download(
            model_name, "model.safetensors", revision=revision
        )
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        tensors = load_file(weights_path)

        self.buckets: tuple[int, int, int, int, int] = tuple(config["buckets"])
        self.q_table: np.ndarray = tensors["q_table"]
        self.row_scales: np.ndarray = tensors["row_scales"].astype(np.float32)
        self.idf_scale: np.ndarray = tensors["idf_scale"].astype(np.float32)
        self.mean_offset: np.ndarray = tensors["mean_offset"].astype(np.float32)
        self.proj_v: np.ndarray | None = (
            tensors["proj_v"].astype(np.float32) if "proj_v" in tensors else None
        )
        self.dim: int = int(self.mean_offset.shape[0])

    def _encode_one(self, text: str) -> np.ndarray:
        counts = _extract_features(text, self.buckets)
        if not counts:
            vec = self.mean_offset.copy()
        else:
            idxs = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
            tfs = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
            vals = (1.0 + np.log(tfs)) * self.idf_scale[idxs]
            norm_sq = float(np.dot(vals, vals))
            if norm_sq > 1e-12:
                eff_w = (vals * (1.0 / math.sqrt(norm_sq))) * self.row_scales[idxs]
                nz = eff_w != 0.0
                if np.any(nz):
                    raw = eff_w[nz] @ self.q_table[idxs[nz]].astype(np.float32)
                    vec = (
                        raw @ self.proj_v if self.proj_v is not None else raw
                    ) + self.mean_offset
                else:
                    vec = self.mean_offset.copy()
            else:
                vec = self.mean_offset.copy()
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec.astype(np.float32, copy=False)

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
        sentences = [text for batch in inputs for text in batch["text"]]
        if not sentences:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((len(sentences), self.dim), dtype=np.float32)
        for i, text in enumerate(sentences):
            out[i] = self._encode_one(text)
        return out


# Corpus-level training data exposure across Stage 2 (28 subsets of
# lightonai/embeddings-pre-training-curated excluding beir_dbpedia and quora,
# plus PubMedQA, SciQ, MSMARCO, AllNLI) and Stage 3 (squadv2_en, trivia_en,
# miracl_en, mldr_en, msmarco_en from lightonai/embeddings-fine-tuning-filtered-en).
# Stage 1 teacher datasets are inherited automatically via adapted_from.
_HAL_HARRIER_TRAINING_DATA = {
    "AmazonCounterfactualClassification",
    "AmazonPolarityClassification",
    "AmazonReviewsClassification",
    "ArxivClassification",
    "ArxivClusteringP2P",
    "ArxivClusteringS2S",
    "ArXivHierarchicalClusteringP2P",
    "ArXivHierarchicalClusteringS2S",
    "AskUbuntuDupQuestions",
    "BiorxivClusteringP2P",
    "BiorxivClusteringP2P.v2",
    "BiorxivClusteringS2S",
    "BiorxivClusteringS2S.v2",
    "CQADupstackGamingRetrieval",
    "CQADupstackUnixRetrieval",
    "MIRACLRetrieval",
    "MIRACLRetrievalHardNegatives",
    "MSMARCO",
    "MSMARCOHardNegatives",
    "MedrxivClusteringP2P",
    "MedrxivClusteringP2P.v2",
    "MedrxivClusteringS2S",
    "MedrxivClusteringS2S.v2",
    "MultiLongDocRetrieval",
    "NanoMSMARCORetrieval",
    "NanoSCIDOCSRetrieval",
    "RedditClustering",
    "RedditClustering.v2",
    "RedditClusteringP2P",
    "RedditClusteringP2P.v2",
    "SCIDOCS",
    "SciDocsRR",
    "StackExchangeClustering",
    "StackExchangeClustering.v2",
    "StackExchangeClusteringP2P",
    "StackExchangeClusteringP2P.v2",
    "StackOverflowDupQuestions",
    "StackOverflowQA",
    "WikipediaRerankingMultilingual",
    "WikipediaRetrievalMultilingual",
    "XNLI",
    "XNLIV2",
    "YahooAnswersTopicsClassification",
}

hal_static_embedding_harrier_v1 = ModelMeta(
    loader=HALModel,
    name="marcel/hal-static-embedding-harrier-v1",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="284d9028639030c95d7238b29593f9f536814ea9",
    release_date="2026-12-23",
    n_parameters=442_368_448,
    n_embedding_parameters=442_368_448,
    memory_usage_mb=426,
    max_tokens=np.inf,
    embed_dim=448,
    license="apache-2.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["NumPy", "safetensors"],
    reference="https://huggingface.co/marcel/hal-static-embedding-harrier-v1",
    use_instructions=False,
    adapted_from="microsoft/harrier-oss-v1-27b",
    superseded_by=None,
    training_datasets=_HAL_HARRIER_TRAINING_DATA,
    public_training_code="https://github.com/marcelbischoff/static-encoder",
    public_training_data=(
        "https://huggingface.co/datasets/lightonai/embeddings-pre-training-curated; "
        "https://huggingface.co/datasets/lightonai/embeddings-fine-tuning-filtered-en"
    ),
    modalities=["text"],
    contacts=["marcelbischoff"],
)
