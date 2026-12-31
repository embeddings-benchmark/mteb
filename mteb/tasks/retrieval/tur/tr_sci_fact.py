from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRSciFact(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TRSciFact",
        dataset={
            "path": "trmteb/scifact-tr",
            "revision": "e86dcd706c591848eed192fe6376a9ad4675854d",
        },
        description="Turkish machine translation of SciFact (TR-MTEB): given a scientific claim, retrieve the "
        "abstracts that support or refute it. TR-MTEB v1.1 evaluates the full corpus with all relevant "
        "documents of each query; the v1 fork loaded at most 2,048 qrel rows, cut the corpus to their "
        "documents and kept one positive per query. The corpus titles are untranslated English and are kept as released.",
        reference="https://github.com/allenai/scifact",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2020-01-01", "2020-12-31"),
        domains=["Academic", "Medical", "Written"],
        task_subtypes=["Claim verification"],
        license="multiple",  # claims CC BY 4.0, abstracts (S2ORC) ODC-By 1.0
        annotations_creators="expert-annotated",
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
        adapted_from=["SciFact"],
        prompt={
            "query": "Bilimsel bir iddia verildiğinde, iddiayı destekleyen veya çürüten belgeleri getir"
        },
    )
