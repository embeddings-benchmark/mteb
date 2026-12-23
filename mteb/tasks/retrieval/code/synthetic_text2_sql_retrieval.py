from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_EVAL_SPLIT = "test"


class SyntheticText2SQLRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SyntheticText2SQL",
        description="The dataset is a collection of natural language queries and their corresponding sql snippets. The task is to retrieve the most relevant code snippet for a given query.",
        reference="https://huggingface.co/datasets/gretelai/synthetic_text_to_sql",
        dataset={
            "path": "CoIR-Retrieval/synthetic-text2sql",
            "revision": "686b87296c3a0191b5d9415a00526c62db9fce09",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=[_EVAL_SPLIT],
        eval_langs=["eng-Latn", "sql-Code"],
        main_score="ndcg_at_10",
        date=("2019-01-01", "2019-12-31"),
        domains=["Programming", "Written"],
        task_subtypes=["Code retrieval"],
        license="mit",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        superseded_by="SyntheticText2SQL.v2",
        bibtex_citation=None,
    )


class SyntheticText2SQLRetrievalV2(AbsTaskRetrieval):
    metadata = SyntheticText2SQLRetrieval.metadata.model_copy(
        update={
            "name": "SyntheticText2SQL.v2",
            "description": (
                f"{SyntheticText2SQLRetrieval.metadata.description} "
                "Version 2 uses the test split of the current release of the source dataset. Version 1 has the test "
                "split of its first release, where 5,513 of the 5,851 test pairs were also in the train split; they "
                "were replaced in May 2024. As in version 1, the SQL of both splits forms the corpus, now with each "
                "distinct SQL once (105,039 documents)."
            ),
            "dataset": {
                "path": "gretelai/synthetic_text_to_sql",
                "revision": "740ab236e64503fba51be1101df7a1be83bf455d",
            },
            "date": ("2024-03-21", "2024-05-10"),
            "license": "apache-2.0",
            "annotations_creators": "LM-generated",
            "sample_creation": "LM-generated and verified",
            "adapted_from": ["SyntheticText2SQL"],
            "superseded_by": None,
        }
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        source = load_dataset(**self.metadata.dataset, num_proc=num_proc)

        corpus_ids: dict[str, str] = {}
        for split in ("train", "test"):
            for i, sql in enumerate(source[split]["sql"]):
                corpus_ids.setdefault(sql.strip(), f"{split}-{i}")

        test = source["test"]
        query_ids = [f"q{i}" for i in range(len(test))]
        self.dataset = {
            "default": {
                "test": RetrievalSplitData(
                    corpus=Dataset.from_dict(
                        {"id": list(corpus_ids.values()), "text": list(corpus_ids)}
                    ),
                    queries=Dataset.from_dict(
                        {"id": query_ids, "text": test["sql_prompt"]}
                    ),
                    relevant_docs={
                        query_id: {corpus_ids[sql.strip()]: 1}
                        for query_id, sql in zip(query_ids, test["sql"], strict=True)
                    },
                    top_ranked=None,
                )
            }
        }
        self.data_loaded = True
