from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class PhotoWikiQAIT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="PhotoWikiQAIT2TRetrieval",
        description="Find the Wikipedia passage that answers a question about the animal, plant, fungus or landmark in "
        "a photo. The question does not name the subject. Questions are from Encyclopedic-VQA.",
        reference="https://github.com/google-research/google-research/tree/master/encyclopedic_vqa",
        dataset={
            "path": "mteb/PhotoWikiQAIT2TRetrieval",
            "revision": "60753efec392104c563c8f5c16c82c14cc7b96b5",
        },
        type="Any2AnyRetrieval",
        category="it2t",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # start of Wikipedia to the newest article version used
        date=("2001-01-15", "2025-08-31"),
        domains=["Encyclopaedic"],
        task_subtypes=["Question Answering Retrieval"],
        # questions CC BY 4.0; photos CC0, CC BY and CC BY-SA, per file; passages CC BY-SA 4.0
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=r"""
@inproceedings{mensink_encyclopedic_2023,
  author = {Mensink, Thomas and Uijlings, Jasper and Castrejon, Lluis and Goel, Arushi and Cadar, Felipe and Zhou, Howard and Sha, Fei and Araujo, Andr{\'e} and Ferrari, Vittorio},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages = {3113--3124},
  title = {Encyclopedic VQA: Visual questions about detailed properties of fine-grained categories},
  year = {2023},
}
""",
        prompt={
            "query": "Given a photo and a question about what it shows, retrieve the passage that answers the question."
        },
        superseded_by="PhotoWikiQAIT2TRetrieval.v2",
    )


class PhotoWikiQAIT2TRetrievalV2(PhotoWikiQAIT2TRetrieval):
    metadata = PhotoWikiQAIT2TRetrieval.metadata.model_copy(
        update={
            "name": "PhotoWikiQAIT2TRetrieval.v2",
            "description": PhotoWikiQAIT2TRetrieval.metadata.description
            + " Version 2 uses the photos and passages that two models agree on.",
            "dataset": {
                "path": "mteb/PhotoWikiQAIT2TRetrieval",
                "revision": "3c96ae89961b707e097dcbfd34cfa834257c3dda",
            },
            "date": ("2001-01-15", "2025-08-20"),
            "adapted_from": ["PhotoWikiQAIT2TRetrieval"],
            "superseded_by": None,
        }
    )
