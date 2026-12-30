from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class METI2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="METI2IRetrieval",
        description="Retrieve photos of more than 224k artworks.",
        reference="https://arxiv.org/abs/2202.01747",
        dataset={
            "path": "mteb/met",
            "revision": "c4994f2da3df0a6e20a310048a04be49da7282c3",
        },
        type="Any2AnyRetrieval",
        category="i2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_1",
        date=("2021-12-06", "2021-12-14"),  # conference dates
        domains=["Encyclopaedic"],
        task_subtypes=["Object recognition"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        modalities=["image"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{ypsilantis_met_2021,
  author = {Ypsilantis, Nikolaos-Antonios and Garcia, Noa and Han, Guangxing and Ibrahimi, Sarah and Van Noord, Nanne and Tolias, Giorgos},
  booktitle = {Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)},
  title = {The met dataset: Instance-level recognition for artworks},
  year = {2021},
}
""",
    )
    skip_first_result = True


class METVisitorPhotosI2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="METVisitorPhotosI2IRetrieval",
        description=(
            "Given a photo that a visitor took of an object in The Metropolitan Museum of Art, find the museum's "
            "catalogue photos of that object."
        ),
        reference="https://arxiv.org/abs/2202.01747",
        dataset={
            "path": "mteb/METVisitorPhotosI2IRetrieval",
            "revision": "e7585e592924874278ef01a92696121f2d44cf66",
        },
        type="Any2AnyRetrieval",
        category="i2i",
        modalities=["image"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # construction of the dataset, from the datasheet in the paper
        date=("2020-09-01", "2021-09-30"),
        domains=["Encyclopaedic"],
        task_subtypes=["Object recognition"],
        # the labels; the photos are public domain, CC0, CC BY 2.0 or CC BY-SA 2.0, listed in attribution.csv on the Hub
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        prompt={
            "query": "Given a photo of a museum object taken by a visitor, retrieve catalogue photos of the same object."
        },
        bibtex_citation=r"""
@inproceedings{ypsilantis_met_2021,
  author = {Ypsilantis, Nikolaos-Antonios and Garcia, Noa and Han, Guangxing and Ibrahimi, Sarah and Van Noord, Nanne and Tolias, Giorgos},
  booktitle = {Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)},
  title = {The met dataset: Instance-level recognition for artworks},
  year = {2021},
}
""",
    )
