"""CPU lexical retrieval with a corpus-wide switch for long documents.

Install this MTEB checkout with pip. There are no weights, external services,
model-specific packages or native build steps. Example::

    import mteb
    from datasets import Dataset

    model = mteb.get_model(
        "HarnessApex/memory-long-passage-v1", "ab5a633c70cba0ff1b0dd83ff3c38da7caccfb17"
    )
    model.index(Dataset.from_list([{"id": "a", "text": "forest"}, {"id": "b", "text": "river"}]))
    result = model.search(Dataset.from_list([{"id": "q", "text": "river"}]), top_k=1)
    assert list(result["q"]) == ["b"]

If any text exceeds 65,536 whitespace-delimited words, the entire split uses
document query likelihood (55%) and best-passage BM25 (45%). Otherwise it
uses a Python port of the original Go BM25 scorer. Both return at most 100
hits and break ties by ID. The port uses Python's Unicode normalization and
math library; exact historical scores from the Go backend are not assumed.

Development targeted long-document retrieval and was informed by public
results. No parameters were fitted. This is not a zero-shot claim.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from itertools import takewhile
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix

from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from collections.abc import Iterator

    from scipy.sparse import csc_matrix

    from mteb.types import CorpusDatasetType, QueryDatasetType, RetrievalOutputType

WORD_BUDGET = 65_536
WIDTH = 160
STRIDE = 96
MU = 2500.0
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
SCRIPT = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.I | re.S)
TAG = re.compile(r"<[^<>]{1,1200}>")
STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "to",
        "of",
        "on",
        "in",
        "into",
        "from",
        "for",
        "by",
        "with",
        "as",
        "at",
        "and",
        "or",
        "but",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "does",
        "do",
        "did",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "how",
        "why",
        "when",
        "where",
        "he",
        "she",
        "it",
        "they",
        "him",
        "her",
        "them",
        "his",
        "their",
        "its",
        "this",
        "that",
        "these",
        "those",
        "s",
        "t",
    ]
)


BM25_TERMS = re.compile(
    r"([a-z0-9_.-]+)|[\u1100-\u11ff\u3005-\u3007\u3040-\u30ff\u31f0-\u31ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U000323af]+"
)


def _normalize_run(match: re.Match[str]) -> str:
    """Match the Go scorer's stream-safe NFKC boundary after 30 non-starters."""
    pieces = []
    non_starters = 0
    for char in match[0]:
        decomposed = unicodedata.normalize("NFKD", char)
        if unicodedata.combining(decomposed[0]):
            if non_starters + len(decomposed) > 30:
                pieces.append("\u034f")
                non_starters = 0
            non_starters += len(decomposed)
        else:
            trailing = takewhile(unicodedata.combining, reversed(decomposed))
            non_starters = sum(1 for _ in trailing)
        pieces.append(char)
    return "".join(pieces)


def bm25_tokens(text: str) -> Iterator[str]:
    """Emit ASCII words and interleaved unigrams and bigrams in CJK runs."""
    if not text.isascii():
        text = re.sub(r"[^\x00-\x7f]+", _normalize_run, text)
        text = unicodedata.normalize("NFKC", text)
    for match in BM25_TERMS.finditer(text.lower()):
        if match[1]:
            word = match[1].strip(".-")
            if word:
                yield word
        else:
            run = match[0]
            for position, char in enumerate(run):
                yield char
                if position + 1 < len(run):
                    yield run[position : position + 2]


class DocumentIndex:
    """BM25 over title and body, excluding empty documents from statistics."""

    def __init__(self, docs: list[dict[str, str]]) -> None:
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.lengths: dict[str, int] = {}
        for doc in docs:
            identifier = doc["id"]
            if not identifier or identifier in self.lengths:
                raise ValueError("Document IDs must be non-empty and unique")
            counts = Counter(bm25_tokens(doc["title"] + " " + doc["text"]))
            self.lengths[identifier] = counts.total()
            for term, frequency in counts.items():
                self.postings[term].append((identifier, frequency))
        self.size = sum(length > 0 for length in self.lengths.values())
        self.mean_length = sum(self.lengths.values()) / max(1, self.size)

    def search(self, query: str, limit: int) -> dict[str, float]:
        if limit < 1:
            raise ValueError("top_k must be positive")
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(bm25_tokens(query)):
            matches = self.postings.get(term)
            if not matches:
                continue
            frequency = len(matches)
            weight = math.log(1 + (self.size - frequency + 0.5) / (frequency + 0.5))
            for identifier, count in matches:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[identifier] / self.mean_length)
                scores[identifier] += weight * count * 2.2 / (count + norm)
        order = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
        return {key: len(order) - rank for rank, key in enumerate(order)}


def tokens(text: str) -> list[str]:
    if "<" in text and ">" in text:
        text = html.unescape(TAG.sub(" ", SCRIPT.sub(" ", text)))
    return [w for w in WORDS.findall(text.casefold()) if w not in STOP]


def normalized(values: np.ndarray) -> np.ndarray:
    lo, hi = values.min(), values.max()
    if hi == lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


class PassageIndex:
    """Dirichlet query likelihood plus the strongest overlapping BM25 passage."""

    def __init__(self, docs: list[dict[str, str]]) -> None:
        self.vocab = {}
        self.ids = [d["id"] for d in docs]
        self.lengths = []
        self.starts = []
        global_docs = []
        indices, counts, ends = array("i"), array("i"), array("i", [0])
        lengths = []
        for doc in docs:
            seq = [
                self.vocab.setdefault(w, len(self.vocab))
                for w in tokens(doc["title"] + " " + doc["text"])
            ]
            self.lengths.append(len(seq))
            global_docs.append(Counter(seq))
            self.starts.append(len(lengths))
            for offset in range(0, max(len(seq), 1), STRIDE):
                section = seq[offset : offset + WIDTH]
                hist = Counter(section)
                indices.extend(hist.keys())
                counts.extend(hist.values())
                ends.append(len(indices))
                lengths.append(len(section))
                if offset + WIDTH >= len(seq):
                    break

        n_terms = len(self.vocab)
        self.starts = np.asarray(self.starts)
        self.lengths = np.asarray(self.lengths, dtype=np.float64)
        self.length_prior = np.log(MU / (self.lengths + MU))
        self.document_terms = self.make_doc_index(global_docs, n_terms)
        cf = np.asarray(self.document_terms.sum(axis=0)).ravel()
        self.background = MU * cf / max(cf.sum(), 1)
        tf = csr_matrix(
            (
                np.asarray(counts, dtype=np.float64),
                np.asarray(indices),
                np.asarray(ends),
            ),
            shape=(len(lengths), n_terms),
        )
        lengths = np.asarray(lengths, dtype=np.float64)
        norm = 1.2 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1.0))
        tf.data = 2.2 * tf.data / (tf.data + np.repeat(norm, np.diff(tf.indptr)))
        self.passage_terms = tf.tocsc()
        df = np.diff(self.passage_terms.indptr)
        self.passage_idf = np.log1p((len(lengths) - df + 0.5) / (df + 0.5))

    @staticmethod
    def make_doc_index(histograms: list[Counter[int]], n_terms: int) -> csc_matrix:
        indices, weights, ends = array("i"), array("i"), array("i", [0])
        for hist in histograms:
            indices.extend(hist.keys())
            weights.extend(hist.values())
            ends.append(len(indices))
        return csr_matrix(
            (np.asarray(weights), np.asarray(indices), np.asarray(ends)),
            shape=(len(histograms), n_terms),
        ).tocsc()

    @staticmethod
    def posting(matrix: csc_matrix, term: int) -> tuple[np.ndarray, np.ndarray]:
        start, stop = matrix.indptr[term : term + 2]
        return matrix.indices[start:stop], matrix.data[start:stop]

    def search(self, query: str, k: int) -> dict[str, float]:
        terms = sorted({self.vocab[w] for w in tokens(query) if w in self.vocab})
        full = self.length_prior * len(terms)
        passages = np.zeros(self.passage_terms.shape[0])
        for term in terms:
            d, tf = self.posting(self.document_terms, term)
            full[d] += np.log1p(tf / self.background[term])
            p, weights = self.posting(self.passage_terms, term)
            passages[p] += weights * self.passage_idf[term]
        peak = np.maximum.reduceat(passages, self.starts)
        score = 0.55 * normalized(full) + 0.45 * normalized(peak)
        order = np.argsort(-score, kind="stable")[:k]
        return {self.ids[i]: len(order) - j for j, i in enumerate(order)}


class MemoryLongRetriever:
    def __init__(self, model: str, revision: str, *, device: str | None = None) -> None:
        if (
            model != memory_long_passage.name
            or revision != memory_long_passage.revision
        ):
            raise ValueError("Unexpected model name or revision")
        if device is not None and str(device) != "cpu":
            raise ValueError("This lexical retriever runs on CPU only")

    def index(self, corpus: CorpusDatasetType, **kwargs: Any) -> None:
        docs = sorted(
            (
                dict(id=str(d["id"]), title=d.get("title") or "", text=d["text"])
                for d in corpus
            ),
            key=lambda d: d["id"],
        )
        use_chunks = any(
            len(d["text"]) >= 2 * WORD_BUDGET - 1
            and len(d["text"].split(None, WORD_BUDGET)) > WORD_BUDGET
            for d in docs
        )
        self.retriever = PassageIndex(docs) if use_chunks else DocumentIndex(docs)

    def search(
        self, queries: QueryDatasetType, *, top_k: int, **kwargs: Any
    ) -> RetrievalOutputType:
        from mteb._create_dataloaders import _convert_conv_history_to_query

        results = {}
        for query in queries:
            text = query["text"]
            if not isinstance(text, str):
                text = _convert_conv_history_to_query(query)["text"]
            results[str(query["id"])] = self.retriever.search(text, min(100, top_k))
        return results


memory_long_passage = ModelMeta(
    name="HarnessApex/memory-long-passage-v1",
    revision="ab5a633c70cba0ff1b0dd83ff3c38da7caccfb17",
    loader=MemoryLongRetriever,
    release_date="2026-12-09",
    languages=["eng-Latn"],
    n_parameters=0,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    embed_dim=None,
    license=None,
    open_weights=False,
    max_tokens=None,
    reference=None,
    similarity_fn_name=None,
    framework=[],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    citation=None,
    modalities=["text"],
    model_type=["sparse"],
    output_dtypes=None,
)
