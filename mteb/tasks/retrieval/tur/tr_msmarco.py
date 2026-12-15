from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRMSMARCO(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TRMSMARCO",
        dataset={
            "path": "trmteb/msmarco-tr",
            "revision": "2b8a0775451531a73b268a3eea6c3206dab51cf4",
        },
        description="Turkish machine translation of MS MARCO passage ranking (parsak/msmarco-tr, as packaged for TR-"
        "MTEB): given a web search query, retrieve passages that answer it. The test split is a random "
        "split of the translated train qrels, so all its queries and judgments come from the English MS MARCO "
        "train set, which many embedding models are trained on. 11.3% of its queries (3,563 of 31,571; 12.5% in "
        "v1) also occur in the Turkish train or dev split. The v1.1 data revision drops 47 queries and 8 passages "
        "without text (failed translations) and the test queries whose relevant passages are not in the corpus "
        "(31,571 of 52,960 test queries remain). TR-"
        "MTEB v1.1 evaluates the full corpus with all relevant documents of each query; the v1 fork "
        "loaded at most 2,048 qrel rows, cut the corpus to their documents and kept one positive per "
        "query.",
        reference="https://huggingface.co/datasets/parsak/msmarco-tr",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2016-01-01", "2016-12-31"),
        domains=[
            "Encyclopaedic",
            "Academic",
            "Blog",
            "News",
            "Medical",
            "Government",
            "Reviews",
            "Non-fiction",
            "Social",
            "Web",
        ],
        task_subtypes=["Question answering"],
        license="msr-la-nc",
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
        adapted_from=["MSMARCO"],
        prompt={
            "query": "Bir web arama sorgusu verildiğinde, sorguyu yanıtlayan ilgili metinleri getir"
        },
    )
