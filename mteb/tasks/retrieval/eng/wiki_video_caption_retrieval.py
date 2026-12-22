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
            "revision": "bdf0c3cf440a7f6fbe75d2d1e9802dadb5509575",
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
        # Per file (attribution.csv on the Hub), videos / photos: CC BY-SA 1,076 / 1,059,
        # CC BY 482 / 312, public domain 338 / 321, CC0 106 / 72, FAL 2 / 3,
        # "Attribution" 0 / 14, "Copyrighted free use" 0 / 1. Captions: CC BY-SA 4.0.
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Given a photo of a subject and a caption, retrieve the video of that subject that the caption describes."
        },
    )
