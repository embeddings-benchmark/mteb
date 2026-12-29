from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class WikiVideoCaptionIT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikiVideoCaptionIT2VRetrieval",
        description=(
            "Measures whether a model can combine a photo of a subject with a short caption "
            "to find the matching silent video. The query is the lead photo of an English "
            "Wikipedia article plus the caption editors wrote for a Wikimedia Commons video "
            "in that article; the target is that video, with audio removed."
        ),
        reference="https://huggingface.co/datasets/mteb/WikiVideoCaptionIT2VRetrieval",
        dataset={
            "path": "mteb/WikiVideoCaptionIT2VRetrieval",
            "revision": "716442eb8a39da7f43c714f751ddf32f6068ff26",
        },
        type="Any2AnyRetrieval",
        category="it2v",
        modalities=["image", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("1880-01-01", "2026-12-13"),
        domains=["Encyclopaedic", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        # Per file (attribution.csv on the Hub), videos / photos: CC BY-SA 1,076 / 990,
        # CC BY 482 / 290, public domain 338 / 311, CC0 106 / 69, FAL 2 / 3,
        # "Attribution" 0 / 11, "Copyrighted free use" 0 / 1. Captions: CC BY-SA 4.0.
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Given a photo of a subject and a caption, retrieve the video of that subject that the caption describes."
        },
    )


class WikiVideoCaptionMiniIT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikiVideoCaptionMiniIT2VRetrieval",
        description=(
            "Retrieve the video of a subject from a photo of it and a caption, using 1,000 random "
            "queries and their 985 Wikimedia Commons videos."
        ),
        reference="https://huggingface.co/datasets/mteb/WikiVideoCaptionMiniIT2VRetrieval",
        dataset={
            "path": "mteb/WikiVideoCaptionMiniIT2VRetrieval",
            "revision": "f45929afbbd5b83e1abb2e933e5163abc71b8529",
        },
        type="Any2AnyRetrieval",
        category="it2v",
        modalities=["image", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("1880-01-01", "2026-12-13"),
        domains=["Encyclopaedic", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        # The license of each file is in attribution.csv on the Hub.
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Given a photo of a subject and a caption, retrieve the video of that subject that the caption describes."
        },
        adapted_from=["WikiVideoCaptionIT2VRetrieval"],
    )
