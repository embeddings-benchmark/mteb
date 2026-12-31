from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CommonsAnimalBehaviorIT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsAnimalBehaviorIT2VRetrieval",
        description=(
            "Retrieve videos of the animal species in a photo doing what a short text asks for, "
            "for example feeding its young or taking a bath. The text does not name the animal, "
            "and the corpus holds videos of the same species doing other things and of other "
            "species doing the same."
        ),
        reference="https://commons.wikimedia.org",
        dataset={
            "path": "mteb/CommonsAnimalBehaviorIT2VRetrieval",
            "revision": "092b963f3dcf0e7af47d95ad8c14266f45f83970",
        },
        type="Any2AnyRetrieval",
        category="it2v",
        modalities=["image", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("1969-05-12", "2026-12-30"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=None,
        prompt={
            "query": "Given a photo of an animal and a text saying what it does, retrieve videos of the same species doing that."
        },
    )
