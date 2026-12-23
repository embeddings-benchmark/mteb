from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_EVAL_SPLIT = "test"


class CosQARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CosQA",
        description="The dataset is a collection of natural language queries and their corresponding code snippets. The task is to retrieve the most relevant code snippet for a given query.",
        reference="https://aclanthology.org/2021.acl-long.442/",
        dataset={
            "path": "CoIR-Retrieval/cosqa",
            "revision": "bc5efb7e9d437246ce393ed19d772e08e4a79535",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=[_EVAL_SPLIT],
        eval_langs=["eng-Latn", "python-Code"],
        main_score="ndcg_at_10",
        date=("2021-05-07", "2021-05-07"),
        domains=["Programming", "Written"],
        task_subtypes=["Code retrieval"],
        license="mit",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        superseded_by="CosQA.v2",
        bibtex_citation=r"""
@inproceedings{huang_cosqa_2021,
  address = {Online},
  author = {Huang, Junjie and Tang, Duyu and Shou, Linjun and Gong, Ming and Xu, Ke and Jiang, Daxin and Zhou, Ming and Duan, Nan},
  booktitle = {Proceedings of the 59th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  doi = {10.18653/v1/2021.acl-long.442},
  editor = {Zong, Chengqing and Xia, Fei and Li, Wenjie and Navigli, Roberto},
  month = {aug},
  pages = {5690--5700},
  publisher = {Association for Computational Linguistics},
  title = {{C}o{SQA}: 20,000+ Web Queries for Code Search and Question Answering},
  url = {https://aclanthology.org/2021.acl-long.442/},
  year = {2021},
}
""",
    )


class CosQARetrievalV2(AbsTaskRetrieval):
    metadata = CosQARetrieval.metadata.model_copy(
        update={
            "name": "CosQA.v2",
            "description": (
                f"{CosQARetrieval.metadata.description} "
                "Version 2 has each distinct code once, which gives the 6,267 codes that the authors retrieve from. "
                "Version 1 has one document per labeled pair of query and code (20,604), so the relevant code of 426 "
                "of the 500 queries also occurs as a document that is not marked relevant."
            ),
            "license": "https://github.com/microsoft/Computational-Use-of-Data-Agreement/blob/master/C-UDA-1.0.md",
            "annotations_creators": "human-annotated",
            "adapted_from": ["CosQA"],
            "superseded_by": None,
        }
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        data = self.dataset["default"]["test"]
        corpus = data["corpus"]
        first_ids: dict[str, str] = {}
        kept_ids = {
            doc_id: first_ids.setdefault(text.strip(), doc_id)
            for doc_id, text in zip(corpus["id"], corpus["text"], strict=True)
        }
        data["corpus"] = corpus.select(
            [i for i, doc_id in enumerate(corpus["id"]) if kept_ids[doc_id] == doc_id]
        )
        data["relevant_docs"] = {
            query_id: {kept_ids[doc_id]: score for doc_id, score in docs.items()}
            for query_id, docs in data["relevant_docs"].items()
        }
