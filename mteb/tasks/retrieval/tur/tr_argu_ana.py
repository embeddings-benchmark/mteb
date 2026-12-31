from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRArguAna(AbsTaskRetrieval):
    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="TRArguAna",
        dataset={
            "path": "trmteb/arguana-tr",
            "revision": "4203e5689c6d90cc89b4a75d7d084e35b1355a97",
        },
        description="Turkish machine translation of ArguAna (TR-MTEB): given an argument, retrieve the best counter-"
        "argument. The corpus titles are untranslated English topic labels and are kept as released.",
        reference="http://argumentation.bplaced.net/arguana/data",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2018-01-01", "2018-07-01"),
        domains=["Social", "Web", "Written"],
        task_subtypes=["Discourse coherence"],
        license="not specified",
        annotations_creators="derived",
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
        adapted_from=["ArguAna"],
        prompt={"query": "Bir iddia verildiğinde, iddiayı çürüten belgeleri bulun"},
    )
