from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SweRiksdagQARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SweRiksdagQARetrieval",
        description=(
            "Retrieval of official Swedish ministerial answers given written parliamentary "
            "questions. Evaluates asymmetric query-to-document retrieval (7.63x length ratio) "
            "across 534 one-to-one question-answer pairs from the 2025/26 Swedish Parliament "
            "(Riksdagen) session (CC0 public domain), with headers, question IDs, and opening "
            "question-recap paragraphs stripped."
        ),
        reference="https://huggingface.co/datasets/naiss-se/swe-riksdag-qa-retrieval",
        dataset={
            "path": "naiss-se/swe-riksdag-qa-retrieval",
            "revision": "f053684e95b12eed92b7de2f8f08c4a1291a12d7",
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
