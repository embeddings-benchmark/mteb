from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TATQARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TATQARetrieval",
        description="A financial retrieval task built from the dev set of TAT-QA, a question answering benchmark over hybrid tabular and textual content from real company annual reports. Each query is a question written by finance experts (e.g., 'What was the percentage change in total revenue between 2018 and 2019?'), and each document is one report excerpt: a financial table rendered row by row followed by its accompanying paragraphs. The task is to retrieve the excerpt(s) the question was written about; identical questions asked over different excerpts were merged into one query with several relevant documents. This is the text variant of TAT-QA, as used in FinMTEB, with each excerpt kept once in the corpus; see JinaVDRTatQARetrieval for the visual document variant. Scores are not directly comparable to FinMTEB's because the data was rebuilt from the upstream source.",
        reference="https://aclanthology.org/2021.acl-long.254",
        dataset={
            "path": "9mark9/TATQARetrieval",
            "revision": "173173dbe446f617029b15e16a8c399fb476b461",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2018-01-01", "2020-12-31"),
        domains=["Financial", "Written"],
        task_subtypes=["Question answering"],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{zhu-etal-2021-tat,
  address = {Online},
  author = {Zhu, Fengbin and Lei, Wenqiang and Huang, Youcheng and Wang, Chao and Zhang, Shuo and Lv, Jiancheng and Feng, Fuli and Chua, Tat-Seng},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  doi = {10.18653/v1/2021.acl-long.254},
  pages = {3277--3287},
  publisher = {Association for Computational Linguistics},
  title = {{TAT}-{QA}: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance},
  url = {https://aclanthology.org/2021.acl-long.254},
  year = {2021},
}
""",
        prompt={
            "query": "Given a financial question, retrieve the financial report table and text that answer the question"
        },
    )
