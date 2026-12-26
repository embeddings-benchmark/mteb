from __future__ import annotations

from typing import Any

from datasets import Audio

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

from .afri_mcqa_retrieval import _BIBTEX

_DATASET = {
    "path": "vnahata/AfriMCQA-multiple-choice",
    "revision": "eb657c1310f8d2abd22ff19cd73926bb83b695bb",
}

_LANGUAGES = {
    "twi": ["twi-Latn"],
    "amh": ["amh-Ethi"],
    "nya": ["nya-Latn"],
    "hau": ["hau-Latn"],
    "ibo": ["ibo-Latn"],
    "kik": ["kik-Latn"],
    "kin": ["kin-Latn"],
    "lin": ["lin-Latn"],
    "lug": ["lug-Latn"],
    # Afri-MCQA's Oromo is the West Central variety, so `gaz` rather than the `orm`
    # macrolanguage
    "orm": ["gaz-Latn"],
    "sot": ["sot-Latn"],
    "tsn": ["tsn-Latn"],
    "som": ["som-Latn"],
    "tir": ["tir-Ethi"],
    "yor": ["yor-Latn"],
    "zul": ["zul-Latn"],
}

# Sesotho and Zulu speakers recorded no English.
_ENG_LANGUAGES = {
    f"{lang}_eng": ["eng-Latn"] for lang in _LANGUAGES if lang not in {"sot", "zul"}
}

_SOURCE = (
    "Culturally grounded multiple choice questions about photographs, written and "
    "recorded aloud by native speakers of 16 African languages. Each question is ranked "
    "against its own answer options (its correct answer and its distractors), as in the "
    "source's multiple choice setup, and its relevant document is the correct option."
)

_CONSTRUCTION = (
    "Built from the official dev split, the only one with an answer key. Rows missing "
    "what the task needs or listing their answer among their own distractors are "
    "dropped, and the same question about the same photograph is kept once. "
    "Construction script: scripts/data/afri_mcqa_multiple_choice/create_data.py."
)

_COMMON: dict[str, Any] = {
    "reference": "https://aclanthology.org/2026.acl-long.1869/",
    "dataset": _DATASET,
    "type": "Any2AnyMultilingualRetrieval",
    "eval_splits": ["dev"],
    "main_score": "ndcg_at_10",
    "date": ("2025-01-01", "2026-01-15"),
    "task_subtypes": ["Question answering"],
    "license": "cc-by-nc-4.0",
    "annotations_creators": "human-annotated",
    "dialect": [],
    "sample_creation": "created",
    "bibtex_citation": _BIBTEX,
    "is_beta": True,
}


def _keep_queries(task: AbsTaskRetrieval, drop: str, need_audio: bool) -> None:
    """Drop the query column a task does not use, and queries without a recording."""
    for subset in task.dataset.values():
        for split in subset.values():
            queries = split["queries"]
            if need_audio:
                raw = queries.cast_column("audio", Audio(decode=False))
                raw = raw.filter(lambda a: a is not None, input_columns=["audio"])
                queries = raw.cast_column("audio", Audio())
                keep = set(queries["id"])
                split["relevant_docs"] = {
                    q: d for q, d in split["relevant_docs"].items() if q in keep
                }
            split["queries"] = queries.remove_columns(drop)


class AfriMCQAIT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAIT2TRetrieval",
        description=(
            f"{_SOURCE} The query is a photograph and a written question about it in "
            f"the native language. {_CONSTRUCTION}"
        ),
        category="it2t",
        modalities=["image", "text"],
        eval_langs=_LANGUAGES,
        domains=["Scene"],
        prompt={"query": "Find the answer to this question about the image."},
        **_COMMON,
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _keep_queries(self, drop="audio", need_audio=False)


class AfriMCQAIA2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAIA2TRetrieval",
        description=(
            f"{_SOURCE} The query is a photograph and a native speaker's recording of a "
            "question about it in their own language; the written question is not part "
            f"of the query, so the model has to understand the speech. {_CONSTRUCTION}"
        ),
        category="ia2t",
        modalities=["image", "audio", "text"],
        eval_langs=_LANGUAGES,
        domains=["Scene", "Spoken"],
        prompt={"query": "Find the answer to the spoken question about the image."},
        **_COMMON,
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _keep_queries(self, drop="text", need_audio=True)


class AfriMCQAIA2TEngRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAIA2TEngRetrieval",
        description=(
            f"{_SOURCE} The query is a photograph and the same speakers' English "
            "recording of a question about it; the corpus pools the English options. "
            "Subsets are named for the speakers' language; Sesotho and Zulu recorded no "
            f"English. {_CONSTRUCTION}"
        ),
        category="ia2t",
        modalities=["image", "audio", "text"],
        eval_langs=_ENG_LANGUAGES,
        domains=["Scene", "Spoken"],
        prompt={"query": "Find the answer to the spoken question about the image."},
        **_COMMON,
    )
