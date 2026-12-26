from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@inproceedings{mensink_encyclopedic_2023,
  author = {Mensink, Thomas and Uijlings, Jasper and Castrejon, Lluis and Goel, Arushi and Cadar, Felipe and Zhou, Howard and Sha, Fei and Araujo, Andr{\'e} and Ferrari, Vittorio},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages = {3113--3124},
  title = {Encyclopedic VQA: Visual questions about detailed properties of fine-grained categories},
  year = {2023},
}
"""


class EncyclopediaVQAIT2ITRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EncyclopediaVQAIT2ITRetrieval",
        description="Retrieval Wiki passage and image and passage to answer query about an image.",
        reference="https://github.com/google-research/google-research/tree/master/encyclopedic_vqa",
        dataset={
            "path": "mteb/UMRB-EncyclopediaVQA",
            "revision": "e1fe15f40860e85ecc4567b4031b52e9bda21d26",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_5",
        date=("2023-01-01", "2023-07-20"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="created",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Obtain illustrated documents that correspond to the inquiry alongside the provided image."
        },
    )


class EncyclopediaVQAIT2ITHardNegatives(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EncyclopediaVQAIT2ITHardNegatives",
        description=(
            "Retrieval Wiki passage and image and passage to answer query about an image. A smaller version of "
            "EncyclopediaVQAIT2ITRetrieval with 1,498 random queries. The corpus has their documents and the top 7 "
            "documents of seven embedding models for each query (16,777 of 68,313 documents). Identical documents "
            "are merged and all images are RGB."
        ),
        reference="https://github.com/google-research/google-research/tree/master/encyclopedic_vqa",
        dataset={
            "path": "mteb/EncyclopediaVQAIT2ITHardNegatives",
            "revision": "6f579c8b244c202f6adf90f724c96867099b6a06",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_5",
        date=("2023-01-01", "2023-07-20"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="created",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Obtain illustrated documents that correspond to the inquiry alongside the provided image."
        },
        adapted_from=["EncyclopediaVQAIT2ITRetrieval"],
    )
