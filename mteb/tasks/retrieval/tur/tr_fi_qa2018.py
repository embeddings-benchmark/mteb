from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRFiQA2018(AbsTaskRetrieval):
    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="TRFiQA2018",
        dataset={
            "path": "trmteb/fiqa-tr",
            "revision": "eed79fcb90b4d6ded3a035436bc4b300db00cbb0",
        },
        description="Turkish machine translation of FiQA-2018 (TR-MTEB): given a financial question, retrieve user "
        "answers. TR-MTEB v1.1 evaluates the full corpus with all relevant documents of each query; the "
        "v1 fork loaded at most 2,048 qrel rows, cut the corpus to their documents and kept one positive "
        "per query.",
        reference="https://sites.google.com/view/fiqa/",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2018-01-01", "2018-12-31"),
        domains=["Written", "Financial"],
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
        adapted_from=["FiQA2018"],
        prompt={
            "query": "Bir finansal soru verildiğinde, soruyu en iyi yanıtlayan kullanıcı yanıtlarını alın"
        },
    )
