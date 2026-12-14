from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SweRiksdagQARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SweRiksdagQARetrieval",
        description=(
            "Asymmetric Swedish public-domain (CC0) Q->A retrieval from 2025/26 Swedish "
            "Parliament (Riksdagen) written parliamentary questions paired 1-to-1 with "
            "official ministerial answers (7.63x query-to-document length ratio), with "
            "all headers, question IDs, and opening question-recap paragraphs stripped."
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
        bibtex_citation=r"""
@misc{moell_swe_riksdag_qa_retrieval_2026,
  author = {Mo{\"e}ll, Birger},
  title = {SweRiksdagQARetrieval: Asymmetric Swedish Public-Domain Parliamentary QA Retrieval Benchmark},
  year = {2026},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/naiss-se/swe-riksdag-qa-retrieval},
}
""",
    )
