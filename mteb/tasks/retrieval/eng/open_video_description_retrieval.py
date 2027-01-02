from collections import defaultdict
from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_VIDEO = dict(
    reference="https://doi.org/10.1145/2812802",
    type="Any2AnyRetrieval",
    eval_splits=["test"],
    eval_langs=["eng-Latn"],
    main_score="ndcg_at_10",
    domains=["Web"],
    task_subtypes=["Cross-Modal Retrieval"],
    # CC BY 2.0 or CC BY-SA 2.0, per video in attribution.csv on the Hub
    license="multiple",
    annotations_creators="derived",
    dialect=[],
    sample_creation="found",
    bibtex_citation=r"""
@article{thomee_yfcc100m_2016,
  author = {Thomee, Bart and Shamma, David A. and Friedland, Gerald and Elizalde, Benjamin and Ni, Karl and Poland, Douglas and Borth, Damian and Li, Li-Jia},
  journal = {Communications of the ACM},
  number = {2},
  pages = {64--73},
  title = {{YFCC100M}: The New Data in Multimedia Research},
  volume = {59},
  year = {2016},
}
""",
)


class OpenVideoDescriptionT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OpenVideoDescriptionT2VRetrieval",
        description=(
            "Retrieve the short video that a description by its uploader belongs to."
            " The videos are everyday videos that people put on Flickr, from YFCC100M."
        ),
        dataset={
            "path": "mteb/OpenVideoDescriptionT2VRetrieval",
            "revision": "2f0c593be291651dd5cbe5dbe10b3748e72f1639",
        },
        category="t2v",
        modalities=["text", "video"],
        date=("2002-03-01", "2014-04-24"),
        prompt={"query": "Find the video that matches this description."},
        **_VIDEO,
        superseded_by="OpenVideoDescriptionT2VRetrieval.v2",
    )


class OpenVideoDescriptionV2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OpenVideoDescriptionV2TRetrieval",
        description=(
            "Retrieve the description that the uploader wrote for a short video."
            " The videos are everyday videos that people put on Flickr, from YFCC100M."
        ),
        dataset={
            "path": "mteb/OpenVideoDescriptionT2VRetrieval",
            "revision": "2f0c593be291651dd5cbe5dbe10b3748e72f1639",
        },
        category="v2t",
        modalities=["video", "text"],
        date=("2002-03-01", "2014-04-24"),
        prompt={"query": "Find the description that matches this video."},
        **_VIDEO,
        superseded_by="OpenVideoDescriptionV2TRetrieval.v2",
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Reuse the T2V data with the roles swapped: videos become queries, descriptions the corpus."""
        for subset in self.dataset.values():
            for split_data in subset.values():
                split_data["queries"], split_data["corpus"] = (
                    split_data["corpus"],
                    split_data["queries"],
                )
                relevant_docs: dict[str, dict[str, int]] = defaultdict(dict)
                for query_id, docs in split_data["relevant_docs"].items():
                    for doc_id, score in docs.items():
                        relevant_docs[doc_id][query_id] = score
                split_data["relevant_docs"] = dict(relevant_docs)


class OpenVideoDescriptionT2VRetrievalV2(OpenVideoDescriptionT2VRetrieval):
    metadata = OpenVideoDescriptionT2VRetrieval.metadata.model_copy(
        update={
            "name": "OpenVideoDescriptionT2VRetrieval.v2",
            "description": OpenVideoDescriptionT2VRetrieval.metadata.description
            + " Version 2 uses the videos and descriptions that two models agree on.",
            "dataset": {
                "path": "mteb/OpenVideoDescriptionT2VRetrieval",
                "revision": "e26736ba99d13eb09b5c250e88183c3cdb4a2c48",
            },
            "date": ("2002-03-01", "2014-04-18"),
            "adapted_from": ["OpenVideoDescriptionT2VRetrieval"],
            "superseded_by": None,
        }
    )


class OpenVideoDescriptionV2TRetrievalV2(OpenVideoDescriptionV2TRetrieval):
    metadata = OpenVideoDescriptionV2TRetrieval.metadata.model_copy(
        update={
            "name": "OpenVideoDescriptionV2TRetrieval.v2",
            "description": OpenVideoDescriptionV2TRetrieval.metadata.description
            + " Version 2 uses the videos and descriptions that two models agree on.",
            "dataset": OpenVideoDescriptionT2VRetrievalV2.metadata.dataset,
            "date": ("2002-03-01", "2014-04-18"),
            "adapted_from": ["OpenVideoDescriptionV2TRetrieval"],
            "superseded_by": None,
        }
    )
