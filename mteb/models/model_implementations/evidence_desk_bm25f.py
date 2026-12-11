from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from math import log
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mteb.models.model_meta import ModelMeta
    from mteb.types import (
        CorpusDatasetType,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )


_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "does",
        "for",
        "how",
        "in",
        "is",
        "it",
        "of",
        "the",
        "to",
        "what",
    }
)
_NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(
        (
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        )
    )
}
_UNITS = {
    "hr": "hour",
    "hrs": "hour",
    "hours": "hour",
    "days": "day",
    "yrs": "year",
    "years": "year",
}
_WORDS = re.compile(r"[^\W_]+")
_APOSTROPHES = str.maketrans("", "", "'\u2019")
_K1 = 1.2


def _token_length(token: str) -> int:
    # The original tokenizer measures lengths in UTF-16 code units.
    return len(token) if token.isascii() else len(token.encode("utf-16-le")) // 2


def _normalize_token(token: str) -> str:
    token = _NUMBER_WORDS.get(token, token)
    if token in _UNITS:
        return _UNITS[token]
    length = _token_length(token)
    if length > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if length > 4 and token.endswith(("sses", "ches", "shes", "xes", "zes")):
        return token[:-2]
    if length > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower().translate(_APOSTROPHES)
    return [
        term
        for word in _WORDS.findall(normalized)
        if (term := _normalize_token(word)) not in _STOP_WORDS
        and (_token_length(term) > 1 or term in "0123456789")
    ]


def _heading_number(title: str) -> str:
    """Extract the leading numeric section identifier from the heading."""
    title = title.lstrip()
    end = 0
    for i, char in enumerate(title):
        if unicodedata.category(char).startswith("N"):
            end = i + 1
        elif not (
            end
            and char in ".-"
            and i + 1 < len(title)
            and unicodedata.category(title[i + 1]).startswith("N")
        ):
            break
    return title[:end]


def _term_postings(
    docs: dict[int, list[int]], norms: list[tuple[float, float, float]]
) -> list[tuple[int, float]]:
    df = len(docs)
    idf = log(1 + (len(norms) - df + 0.5) / (df + 0.5))
    postings = []
    for doc_index, (body, title, identifier) in docs.items():
        body_norm, title_norm, heading_norm = norms[doc_index]
        # The title is both the title field and the local heading in the
        # archived recipe. Top-level headings have no routing bonus.
        frequency = body / body_norm
        frequency += (0.35 * title) / title_norm
        frequency += (0.45 * title) / heading_norm
        frequency += 3.5 * identifier
        score = idf * ((_K1 + 1) * frequency) / (_K1 + frequency)
        postings.append((doc_index, score))
    return postings


def _build_postings(
    counts: dict[str, dict[int, list[int]]], lengths: list[tuple[int, int]]
) -> dict[str, list[tuple[int, float]]]:
    size = len(lengths) or 1
    avg_body = sum(body for body, _ in lengths) / size or 1.0
    avg_title = sum(title for _, title in lengths) / size or 1.0
    norms = [
        (
            1 - 0.75 + 0.75 * (body / avg_body),
            1 - 0.35 + 0.35 * (title / avg_title),
            1 - 0.30 + 0.30 * (title / avg_title),
        )
        for body, title in lengths
    ]
    return {term: _term_postings(docs, norms) for term, docs in counts.items()}


class EvidenceDeskBM25F:
    """The original Evidence Desk lexical recipe for flat title/abstract corpora."""

    def __init__(self, model_meta: ModelMeta) -> None:
        self.mteb_model_meta = model_meta
        self._ids: list[str] | None = None
        self._postings: dict[str, list[tuple[int, float]]] = {}

    def index(self, corpus: CorpusDatasetType, **kwargs: Any) -> None:
        """Index document text using the flat-corpus BM25F fields."""
        ids: list[str] = []
        lengths: list[tuple[int, int]] = []
        counts: dict[str, dict[int, list[int]]] = defaultdict(dict)
        for index, doc in enumerate(corpus):
            doc_id = doc["id"]
            title = (doc.get("title") or "").strip() or doc_id
            fields = (
                _tokens(doc["text"]),
                _tokens(title),
                _tokens(_heading_number(title)),
            )
            lengths.append((len(fields[0]), len(fields[1])))
            ids.append(doc_id)
            for field, tokens in enumerate(fields):
                for term, frequency in Counter(tokens).items():
                    counts[term].setdefault(index, [0, 0, 0])[field] = frequency

        self._postings = _build_postings(counts, lengths)
        self._ids = ids

    def _scores(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(_tokens(query)):
            for doc_index, score in self._postings.get(term, []):
                scores[doc_index] += score
        return scores

    def search(
        self,
        queries: QueryDatasetType,
        *,
        top_k: int,
        top_ranked: TopRankedDocumentsType | None = None,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Return ordinal scores so HybridSearch preserves lexical tie order."""
        ids = self._ids
        if ids is None:
            raise ValueError("Index a corpus before searching")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        results: RetrievalOutputType = {}
        for query in queries:
            scores = self._scores(query["text"])
            if top_ranked is not None:
                allowed = set(top_ranked.get(query["id"], []))
                scores = {i: value for i, value in scores.items() if ids[i] in allowed}
            ranked = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
            # Original RRF uses rank, not BM25F magnitude. MTEB re-sorts its
            # inputs by score, so use strict rank scores to retain source-order ties.
            results[query["id"]] = {
                ids[doc_index]: float(len(ranked) - position)
                for position, doc_index in enumerate(ranked)
            }
        return results
