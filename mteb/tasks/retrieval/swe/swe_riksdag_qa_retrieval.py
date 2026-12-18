from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SweRiksdagQARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SweRiksdagQARetrieval",
        description=(
            "Retrieval of official Swedish ministerial answers given self-contained written "
            "parliamentary questions. Evaluates asymmetric query-to-document retrieval "
            "across 515 strictly one-to-one, deduplicated question-answer pairs from the "
            "2025/26 Swedish Parliament (Riksdagen) session (CC0 public domain), with "
            "headers, question IDs, opening question-recap paragraphs, and context-free "
            "anaphoric queries removed."
        ),
        reference="https://huggingface.co/datasets/naiss-se/swe-riksdag-qa-retrieval",
        dataset={
            "path": "naiss-se/swe-riksdag-qa-retrieval",
            "revision": "993e0c8c13e0803e195c2f472c20b08c87ec3af4",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["swe-Latn"],
        main_score="ndcg_at_10",
        date=("2025-09-01", "2026-12-31"),
        domains=["Government", "Legal", "Written"],
        task_subtypes=["Question answering"],
        license="cc0-1.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        prompt={
            "query": "Given a Swedish parliamentary question, retrieve the official ministerial answer"
        },
        bibtex_citation=None,
    )
