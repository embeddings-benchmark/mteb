from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRNFCorpus(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TRNFCorpus",
        dataset={
            "path": "trmteb/nfcorpus-tr",
            "revision": "c7e02f8114f4ca4ef9c2d47df193415928ef992e",
        },
        description="Turkish machine translation of NFCorpus (TR-MTEB): given a nutrition question, retrieve medical "
        "documents. TR-MTEB v1.1 evaluates the full corpus with all relevant documents of each query; the"
        " v1 fork loaded at most 2,048 qrel rows, cut the corpus to their documents and kept one positive"
        " per query. The corpus titles are untranslated English and are kept as released.",
        reference="https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2016-01-01", "2016-12-31"),
        domains=["Medical", "Academic", "Written"],
        task_subtypes=[],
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
        adapted_from=["NFCorpus"],
        prompt={"query": "Verilen soruya en iyi cevapları veren ilgili belgeleri alın"},
    )
