from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRQuoraRetrieval(AbsTaskRetrieval):
    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="TRQuoraRetrieval",
        dataset={
            "path": "trmteb/quora-tr",
            "revision": "8a6a6ea7f183b94b61212a64f75f5bd7da247c88",
        },
        description="Turkish machine translation of Quora duplicate-question retrieval (TR-MTEB): given a question, "
        "retrieve questions with the same meaning. TR-MTEB v1.1 evaluates the full corpus with all "
        "relevant documents of each query; the v1 fork loaded at most 2,048 qrel rows, cut the corpus to "
        "their documents and kept one positive per query.",
        reference="https://quoradata.quora.com/First-Quora-Dataset-Release-Question-Pairs",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2017-01-01", "2017-12-31"),
        domains=["Written", "Web", "Blog"],
        task_subtypes=["Question answering"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="machine-translated",
        bibtex_citation=r"""
@inproceedings{baysan_tr-mteb_2025,
  address = {Suzhou, China},
  author = {Baysan, Mehmet Selman  and
Gungor, Tunga},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2025},
  doi = {10.18653/v1/2025.findings-emnlp.471},
  pages = {8867--8887},
  publisher = {Association for Computational Linguistics},
  title = {{TR}-{MTEB}: A Comprehensive Benchmark and Embedding Model Suite for {T}urkish Sentence Representations},
  year = {2025},
}
""",
        adapted_from=["QuoraRetrieval"],
        prompt={
            "query": "Bir soru verildiğinde, verilen soruya anlamsal olarak eşdeğer olan soruları geri getirin"
        },
    )
