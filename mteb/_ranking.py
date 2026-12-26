from __future__ import annotations

import heapq
import operator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def rank_documents(
    doc_scores: Iterable[tuple[str, float]], top_k: int | None = None
) -> list[tuple[str, float]]:
    """Rank (document ID, score) pairs by descending score, then descending ID as in trec_eval."""
    if top_k is not None and (isinstance(top_k, bool) or top_k < 0):
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
    key = operator.itemgetter(1, 0)
    if top_k is None:
        return sorted(doc_scores, key=key, reverse=True)
    return heapq.nlargest(top_k, doc_scores, key=key)
