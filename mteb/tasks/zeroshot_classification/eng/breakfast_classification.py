from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class BreakfastZeroShotClassification(AbsTaskRetrieval):
    query_prompt_type = None
    document_prompt_type = None

    metadata = TaskMetadata(
        name="BreakfastZeroShot",
        description="The Breakfast Actions dataset contains 433 videos of 10 breakfast-related activities (e.g. making coffee, preparing cereal, frying eggs) recorded in 18 different kitchens. The task is to classify each video into the correct activity. Used only camera-01 clips, capped at 50 per class across 10 meal classes (~433 test).",
        reference="https://ieeexplore.ieee.org/document/6909500",
        dataset={
            "path": "mteb/BreakfastZeroShot",
            "revision": "942566b24f1f09a286a1c9adf2daaec9c0200580",
        },
        type="VideoZeroshotClassification",
        category="v2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=(
            "2014-06-23",
            "2014-06-28",
        ),
        domains=["Activity", "Instructional"],
        task_subtypes=["Activity recognition"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["video", "text"],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=r"""
@inproceedings{kuehne_language_2014,
  author = {Kuehne, Hilde and Arslan, Ali and Serre, Thomas},
  booktitle = {Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages = {780--787},
  title = {The language of actions: Recovering the syntax and semantics of goal-directed human activities},
  year = {2014},
}
""",
    )
