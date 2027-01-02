from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@inproceedings{ohsong_deep_2016,
  author = {Oh Song, Hyun and Xiang, Yu and Jegelka, Stefanie and Savarese, Silvio},
  booktitle = {Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages = {4004--4012},
  title = {Deep metric learning via lifted structured feature embedding},
  year = {2016},
}
"""


class SOPI2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SOPI2IRetrieval",
        description="Retrieve product photos of 22634 online products.",
        reference="https://paperswithcode.com/dataset/stanford-online-products",
        dataset={
            "path": "mteb/stanford-online-products",
            "revision": "9556adace66a20ac7ef034b6b9dd854c0ed9779f",
        },
        type="Any2AnyRetrieval",
        category="i2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_1",
        date=("2019-07-17", "2019-07-17"),
        domains=["Web"],
        task_subtypes=["Object recognition"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        modalities=["image"],
        sample_creation="found",
        bibtex_citation=_CITATION,
    )
    skip_first_result = True


class SOPMiniI2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SOPMiniI2IRetrieval",
        description=(
            "Given a photo of a product, retrieve the other photos of the same product. A smaller version of "
            "SOPI2IRetrieval with 1,481 products from the test split of the dataset."
        ),
        reference="https://github.com/rksltnl/Deep-Metric-Learning-CVPR16",
        dataset={
            "path": "mteb/SOPMiniI2I",
            "revision": "c17a5fef86d1df59e0e06bbe0771a6629d8ec6fc",
        },
        type="Any2AnyRetrieval",
        category="i2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_1",
        date=("2015-11-19", "2015-11-19"),
        domains=["Web"],
        task_subtypes=["Object recognition"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        modalities=["image"],
        sample_creation="found",
        bibtex_citation=_CITATION,
        adapted_from=["SOPI2IRetrieval"],
    )
