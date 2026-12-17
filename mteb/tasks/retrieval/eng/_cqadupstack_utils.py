import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_REPAIR_OFFSETS_PATH = Path(__file__).with_name("_cqadupstack_repair_offsets.json.gz")


@lru_cache(maxsize=1)
def _load_repair_offsets() -> dict[str, dict[str, dict[str, Any]]]:
    with gzip.open(_REPAIR_OFFSETS_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def _strip_notice_spans(text: str, entry: dict[str, Any]) -> str:
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != entry["sha256"]:
        raise ValueError(
            "CQADupStack corpus document differs from the expected revision for notice repair."
        )
    parts: list[str] = []
    last = 0
    for start, end in entry["spans"]:
        if not (last <= start < end <= len(text)):
            raise ValueError("Invalid or overlapping Unicode character offsets.")
        parts.append(text[last:start])
        last = end
    return "".join(parts) + text[last:]


def clean_cqadupstack_duplicate_notices(
    dataset: dict[str, dict[str, Any]],
    forum: str,
    num_proc: int | None = None,
) -> None:
    """Remove Stack Exchange 'Possible Duplicate:' moderator notices from corpus documents.

    Args:
        dataset: The loaded retrieval dataset mapping subsets to splits.
        forum: CQADupStack subforum key (e.g. ``"android"``, ``"gaming"``).
        num_proc: Optional number of processes passed to ``Dataset.map``.
    """
    edits = _load_repair_offsets()[forum]

    def _clean_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        texts = batch["text"]
        ids = batch["id"]
        cleaned = [
            _strip_notice_spans(text, edits[doc_id]) if doc_id in edits else text
            for doc_id, text in zip(ids, texts, strict=True)
        ]
        return {"text": cleaned}

    for subset in dataset.values():
        for split_data in subset.values():
            corpus = split_data["corpus"]
            present_ids = set(corpus["id"])
            missing_ids = set(edits) - present_ids
            if missing_ids:
                raise ValueError(
                    f"CQADupStack ({forum}) corpus is missing {len(missing_ids)} expected edited documents."
                )
            split_data["corpus"] = corpus.map(
                _clean_batch,
                batched=True,
                num_proc=num_proc,
            )


def build_cqadupstack_v2_metadata(base_metadata: TaskMetadata) -> TaskMetadata:
    """Create `.v2` metadata from a v1 CQADupStack retrieval task's metadata."""
    return base_metadata.model_copy(
        update={
            "name": f"{base_metadata.name}.v2",
            "description": (
                f"{base_metadata.description} "
                "Version 2 removes Stack Exchange 'Possible Duplicate:' moderator "
                "notices from candidate documents to prevent target-query title leakage."
            ),
            "adapted_from": [base_metadata.name],
            "superseded_by": None,
        }
    )


class CQADupstackV2Retrieval(AbsTaskRetrieval):
    """Base class for CQADupStack v2 tasks with duplicate-notice leakage removed."""

    _forum: ClassVar[str]

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Strip Stack Exchange 'Possible Duplicate:' moderator notices from the corpus."""
        clean_cqadupstack_duplicate_notices(
            self.dataset,
            forum=self._forum,
            num_proc=num_proc,
        )
