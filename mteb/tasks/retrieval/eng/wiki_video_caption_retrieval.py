from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class WikiVideoCaptionIT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikiVideoCaptionIT2VRetrieval",
        description=(
            "Image + text to video retrieval from English Wikipedia. The query is an "
            "article's lead photo together with the caption editors wrote for a Wikimedia "
            "Commons video embedded in the article; the target is that video, without audio."
        ),
        reference="https://commons.wikimedia.org/",
        dataset={
            "path": "mteb/WikiVideoCaptionIT2VRetrieval",
            "revision": "cf979e794662214e127c6646542c4a52a006d2e2",
        },
        type="Any2AnyRetrieval",
        category="it2v",
        modalities=["image", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2026-12-01"),
        domains=["Encyclopaedic", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Given a photo of a subject and a caption, retrieve the video of that subject that the caption describes."
        },
    )
