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
            "revision": "138fe1724c31695c78e21dcb6e5481171dcd071c",
        },
        category="t2v",
        modalities=["text", "video"],
        date=("2002-03-01", "2014-04-24"),
        prompt={"query": "Find the video that matches this description."},
        **_VIDEO,
    )


class OpenVideoDescriptionV2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OpenVideoDescriptionV2TRetrieval",
        description=(
            "Retrieve the description that the uploader wrote for a short video."
            " The videos are everyday videos that people put on Flickr, from YFCC100M."
        ),
        dataset={
            "path": "mteb/OpenVideoDescriptionV2TRetrieval",
            "revision": "a86dd506902fdef708a68cf807af6e8d0323503c",
        },
        category="v2t",
        modalities=["video", "text"],
        date=("2002-03-01", "2014-04-24"),
        prompt={"query": "Find the description that matches this video."},
        **_VIDEO,
    )
