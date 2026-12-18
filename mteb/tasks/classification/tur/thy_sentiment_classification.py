from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class THYSentimentClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="THYSentimentClassification",
        description="Sentiment classification of 23,300 manually labelled tweets gathered from the social media "
        "accounts of Turkish Airlines (THY). The dataset has a single split; the v1.1 data revision stores the "
        "stratified 80/20 train/test split that TR-MTEB v1 drew with seed 42.",
        reference="https://hackmd.io/@data-tdd/B1SyZQbyq",
        dataset={
            "path": "trmteb/thy_sa",
            "revision": "c33e57470e03e222740af825662fcfe25b90a95d",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="accuracy",
        date=(
            "2021-01-15",
            "2021-07-09",
        ),  # collection period not stated; the sample tweets on the source page span these dates
        domains=["Reviews", "Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        license="gpl-3.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,  # no article describes this dataset
    )
