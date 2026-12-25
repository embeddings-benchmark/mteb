from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mteb.types import Array


def check_scores(scores: Array | list[float]) -> None:
    """Reject NaNs before ranking can turn them into valid-looking predictions."""
    if isinstance(scores, list):
        has_nan = any(map(math.isnan, scores))
    elif isinstance(scores, np.ndarray):
        has_nan = bool(np.isnan(scores).any())
    else:
        # Reduce first to avoid allocating a mask the size of the full search matrix.
        has_nan = scores.numel() > 0 and bool(scores.amin().isnan())
    if has_nan:
        raise ValueError("NaN values detected in the similarity scores")


def _ranking_key(item: tuple[str, float]) -> tuple[float, str]:
    doc_id, score = item
    if math.isnan(score):
        raise ValueError(f"NaN similarity score for document {doc_id!r}")
    return score, doc_id


def rank_documents(
    doc_scores: Iterable[tuple[str, float]], top_k: int | None = None
) -> list[tuple[str, float]]:
    """Rank (document ID, score) pairs by descending score, then descending ID as in trec_eval."""
    if top_k is None:
        return sorted(doc_scores, key=_ranking_key, reverse=True)
    return heapq.nlargest(top_k, doc_scores, key=_ranking_key)
