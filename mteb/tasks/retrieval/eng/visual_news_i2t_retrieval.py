from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@inproceedings{liu_visual_2021,
  author = {Liu, Fuxiao and Wang, Yinghan and Wang, Tianlu and Ordonez, Vicente},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  pages = {6761--6771},
  title = {Visual News: Benchmark and Challenges in News Image Captioning},
  year = {2021},
}
"""


class VisualNewsI2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="VisualNewsI2TRetrieval",
        description="Retrieval entity-rich captions for news images.",
        reference="https://aclanthology.org/2021.emnlp-main.542/",
        dataset={
            "path": "mteb/mbeir_visualnews_task3",
            "revision": "158d0c0ce9cdd4f292964393de7dd47dc3e87519",
        },
        type="Any2AnyRetrieval",
        category="i2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2020-01-01", "2020-12-31"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="created",
        bibtex_citation=_CITATION,
        prompt={"query": "Find a caption for the news in the given photo."},
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        # fixes https://github.com/embeddings-benchmark/mteb/issues/4436
        self.dataset["default"]["test"]["corpus"] = self.dataset["default"]["test"][
            "corpus"
        ].remove_columns("image")
        self.dataset["default"]["test"]["queries"] = self.dataset["default"]["test"][
            "queries"
        ].remove_columns("text")


class VisualNewsI2THardNegatives(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="VisualNewsI2THardNegatives",
        description=(
            "Retrieval entity-rich captions for news images. A smaller version of VisualNewsI2TRetrieval with 1,500 "
            "random queries. The corpus has their captions and the top 10 captions of ten embedding models for each "
            "query (82,001 of 537,568 captions). Captions under 10 characters are left out."
        ),
        reference="https://aclanthology.org/2021.emnlp-main.542/",
        dataset={
            "path": "mteb/VisualNewsI2THardNegatives",
            "revision": "60f70144933ddf9f7e7782becdc42176320d4a25",
        },
        type="Any2AnyRetrieval",
        category="i2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2020-01-01", "2020-12-31"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="created",
        bibtex_citation=_CITATION,
        prompt={"query": "Find a caption for the news in the given photo."},
        adapted_from=["VisualNewsI2TRetrieval"],
    )
