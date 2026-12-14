from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRCQADupstackGamingRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TRCQADupstackGamingRetrieval",
        dataset={
            "path": "trmteb/cqadupstack-gaming-tr",
            "revision": "b9c746fec7175080de414d81fdfaa6b64ce0485b",
        },
        description="Turkish machine translation of the Gaming subforum of CQADupStack (TR-MTEB): given a question, "
        "retrieve its duplicate questions from StackExchange. TR-MTEB v1.1 evaluates the full corpus with"
        " all relevant documents of each query; the v1 fork loaded at most 2,048 qrel rows, cut the "
        "corpus to their documents and kept one positive per query. The corpus titles are untranslated English and are kept as released.",
        reference="http://nlp.cis.unimelb.edu.au/resources/cqadupstack/",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2015-01-01", "2015-12-31"),
        domains=["Web", "Written"],
        task_subtypes=["Question answering", "Duplicate Detection"],
        license="apache-2.0",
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
        adapted_from=["CQADupstackGamingRetrieval"],
    )
