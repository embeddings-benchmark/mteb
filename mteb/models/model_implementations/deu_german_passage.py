"""German document and passage retrieval on CPU, without weights or a service.

With this revision of MTEB installed, no additional packages are needed::

    import mteb
    from datasets import Dataset

    model = mteb.get_model(
        "HarnessApex/deu-german-passage-v1", "3ea7a76862f5f0e3cc9ffec5e9ea9feef99d36b8"
    )
    model.index(Dataset.from_list([{"id": "a", "text": "Berlin"}, {"id": "b", "text": "Bonn"}]))
    result = model.search(Dataset.from_list([{"id": "q", "text": "Bonn"}]), top_k=1)
    assert list(result["q"]) == ["b"]

After German word and date normalization, BM25 ranks whole documents and
80-token passages (stride 45). Reciprocal rank fusion weights the best
passage 1.5 times as much as the document. Up to 100 hits are returned;
ties are resolved by document ID. Indexing only needs the current corpus.

This method targeted German legal retrieval. Prior aggregate LegalQuAD scores
and two labeled examples were seen during development. No parameters were
fitted and search does not use relevance labels. This is not a zero-shot claim.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from mteb.types import CorpusDatasetType, QueryDatasetType, RetrievalOutputType

Postings = dict[str, list[tuple[int, int]]]

MODEL_NAME = "HarnessApex/deu-german-passage-v1"
REVISION = "3ea7a76862f5f0e3cc9ffec5e9ea9feef99d36b8"


ENDINGS = ("ern", "em", "er", "en", "es", "e", "s")
DATE = re.compile(
    r"\b(\d{1,2})\.\s*(\d{1,2}|[a-zä]+)\.?\s+(\d{4})\b|\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"
)


@cache
def _lexicon() -> tuple[frozenset[str], dict[str, int]]:
    words = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    months = {month: number for number, month in enumerate(words["months"], start=1)}
    return frozenset(words["stop_words"]), months


def features(text: str) -> tuple[list[str], list[str]]:
    stop_words, months = _lexicon()
    text = unicodedata.normalize("NFKC", text).casefold()
    dates = []
    for match in DATE.finditer(text):
        day, month, year = match.group(1, 2, 3) if match[1] else match.group(4, 5, 6)
        month = int(month) if month.isdigit() else months.get(month)
        if month and 1 <= month <= 12:
            dates.append("datum" + year + f"{month:02d}{int(day):02d}")
    tokens = []
    for raw_word in re.findall(r"[^\W\d_]+|\d+", text):
        if raw_word in stop_words:
            continue
        word = raw_word.translate(str.maketrans("äöü", "aou"))
        if word.isalpha():
            for ending in ENDINGS:
                if word.endswith(ending) and len(word) >= 4 + len(ending):
                    word = word[: -len(ending)]
                    break
        tokens.append(word)
    return tokens, dates


def build(
    documents: list[dict[str, str]],
) -> tuple[Postings, list[int], Postings, list[int], list[int]]:
    whole, passages = defaultdict(list), defaultdict(list)
    lengths, passage_lengths, owners = [], [], []
    for idx, doc in enumerate(documents):
        items, dates = features((doc.get("title") or "") + " " + doc["text"])
        full = items + dates
        lengths.append(len(full))
        for term, count in Counter(full).items():
            whole[term].append((idx, count))
        for begin in range(0, max(1, len(items)), 45):
            chunk = items[begin : begin + 80]
            part = len(owners)
            owners.append(idx)
            passage_lengths.append(len(chunk))
            for term, count in Counter(chunk).items():
                passages[term].append((part, count))
            if begin + 80 >= len(items):
                break
    return whole, lengths, passages, passage_lengths, owners


def bm25(index: Postings, lengths: list[int], keys: list[str]) -> list[float]:
    n = len(lengths)
    avg = sum(lengths) / n
    scores = [0.0] * n
    for term in sorted(set(keys)):
        postings = index.get(term, ())
        if not postings:
            continue
        weight = math.log1p((n - len(postings) + 0.5) / (len(postings) + 0.5))
        for doc, count in postings:
            scores[doc] += (
                weight
                * count
                * 2.3
                / (count + 1.3 * (0.45 + 0.55 * lengths[doc] / avg))
            )
    return scores


def lexical_order(scores: list[float], docs: list[dict[str, str]]) -> list[int]:
    return sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i]["_id"]))


class GermanPassageRetriever:
    """MTEB retrieval interface with a corpus index local to each split."""

    def __init__(self, model: str, revision: str, *, device: str | None = None) -> None:
        if model != MODEL_NAME or revision != REVISION:
            raise ValueError("Unexpected model name or revision")
        if device is not None and str(device) != "cpu":
            raise ValueError("This lexical retriever runs on CPU only")

    def index(self, corpus: CorpusDatasetType, **kwargs: Any) -> None:
        self.documents = sorted(
            (
                {"_id": str(d["id"]), "title": d.get("title") or "", "text": d["text"]}
                for d in corpus
            ),
            key=lambda d: d["_id"],
        )
        self.index_data = build(self.documents)

    def rank(self, text: str, top_k: int) -> list[str]:
        docs = self.documents
        whole, lengths, passages, part_lengths, owners = self.index_data
        terms, dates = features(text)
        doc_score = bm25(whole, lengths, terms + dates)
        chunk_score = bm25(passages, part_lengths, terms)
        best = [0.0] * len(docs)
        for part, value in enumerate(chunk_score):
            i = owners[part]
            best[i] = max(best[i], value)
        a, b = lexical_order(doc_score, docs), lexical_order(best, docs)
        fused = [0.0] * len(docs)
        for r in range(len(docs)):
            fused[a[r]] += 1 / (12 + r)
            fused[b[r]] += 1.5 / (12 + r)
        return [docs[i]["_id"] for i in lexical_order(fused, docs)[:top_k]]

    def search(
        self, queries: QueryDatasetType, *, top_k: int, **kwargs: Any
    ) -> RetrievalOutputType:
        from mteb._create_dataloaders import _convert_conv_history_to_query

        results = {}
        for q in queries:
            ordered = self.rank(
                (
                    q["text"]
                    if isinstance(q["text"], str)
                    else _convert_conv_history_to_query(q)["text"]
                ),
                min(top_k, 100),
            )
            results[q["id"]] = {doc: len(ordered) - i for i, doc in enumerate(ordered)}
        return results


deu_german_passage = ModelMeta(
    name=MODEL_NAME,
    revision=REVISION,
    loader=GermanPassageRetriever,
    release_date="2026-12-09",
    languages=["deu-Latn"],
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
