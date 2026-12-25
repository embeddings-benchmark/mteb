from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class DS1000Retrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="DS1000Retrieval",
        superseded_by="DS1000Retrieval.v2",
        description="A code retrieval task based on 1,000 data science programming problems from DS-1000. Each query is a natural language description of a data science task (e.g., 'Create a scatter plot of column A vs column B with matplotlib'), and the corpus contains Python code implementations using libraries like pandas, numpy, matplotlib, scikit-learn, and scipy. The task is to retrieve the correct code snippet that solves the described problem. Queries are problem descriptions while the corpus contains Python function implementations focused on data science workflows.",
        reference="https://huggingface.co/datasets/embedding-benchmark/DS1000",
        dataset={
            "path": "mteb/DS1000Retrieval",
            "revision": "26779eaf6daa2b7984cb33ec450817fd188aab30",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn", "python-Code"],
        main_score="ndcg_at_10",
        date=("2022-01-01", "2022-12-31"),
        domains=["Programming"],
        task_subtypes=["Code retrieval"],
        license="mit",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{lai_ds-1000_2023,
  archiveprefix = {arXiv},
  author = {Yuhang Lai and Chengxi Li and Yiming Wang and Tianyi Zhang and Ruiqi Zhong and Luke Zettlemoyer and Wen-Tau Yih and Daniel Fried and Sida I. Wang and Tao Yu},
  booktitle = {ICML},
  eprint = {2211.11501},
  pages = {18319-18345},
  title = {DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation},
  url = {https://proceedings.mlr.press/v202/lai23b.html},
  year = {2023},
}
""",
    )


class DS1000RetrievalV2(AbsTaskRetrieval):
    """Deduplicate exact code snippets and repeated query–answer pairs."""

    metadata = DS1000Retrieval.metadata.model_copy(
        update={
            "name": "DS1000Retrieval.v2",
            "description": (
                "Retrieve Python solutions to DS-1000 data science problems. "
                "Version 2 keeps the first copy of each identical code document, "
                "remaps relevance judgments to it, and counts each distinct "
                "query and solution pair once."
            ),
            "adapted_from": ["DS1000Retrieval"],
            "superseded_by": None,
        }
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Preserve code whitespace, case and the original single-positive judgments."""
        data = self.dataset["default"]["test"]
        corpus = data["corpus"]
        first_id: dict[str, str] = {}
        canonical: dict[str, str] = {}
        keep_docs = []
        for i, row in enumerate(corpus):
            doc_id = row["id"]
            canonical[doc_id] = first_id.setdefault(row["text"], doc_id)
            if canonical[doc_id] == doc_id:
                keep_docs.append(i)

        # One prompt has two distinct solutions (line markers vs line styles).
        # Deduplicating on prompt alone would discard or merge their labels.
        seen: set[tuple[str, str]] = set()
        keep_queries = []
        qrels = {}
        for i, query in enumerate(data["queries"]):
            query_id = query["id"]
            ((doc_id, score),) = data["relevant_docs"][query_id].items()
            key = (query["text"], canonical[doc_id])
            if key not in seen:
                seen.add(key)
                keep_queries.append(i)
                qrels[query_id] = {canonical[doc_id]: score}

        data["corpus"] = corpus.select(keep_docs)
        data["queries"] = data["queries"].select(keep_queries)
        data["relevant_docs"] = qrels
