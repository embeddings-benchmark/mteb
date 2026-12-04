from typing import Any

from mteb.abstasks import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class FilmShotScaleProbe(AbsTaskClassification):
    metadata = TaskMetadata(
        name="FilmShotScaleProbe",
        description=(
            "Classifying the shot scale of a film still (detail, close up, medium close up, medium shot, "
            "full shot, long shot, extreme long shot) from the 'What a Shot!' dataset of film-grab.com "
            "frames. The test split holds the 863 hand-labelled frames, minus the 4 left 'ambiguous'. "
            "The train split is labelled by a classifier reviewed by a language model, and only "
            "supplies the few training examples of the probe."
        ),
        reference="https://huggingface.co/datasets/szymonrucinski/types-of-film-shots",
        dataset={
            "path": "szymonrucinski/types-of-film-shots",
            "revision": "c8bc68c41c39ab5f4d42c31329900439d752da3a",
        },
        type="ImageClassification",
        category="i2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-01", "2026-06-30"),  # estimated, the card gives no dates
        domains=["Entertainment", "Web"],
        task_subtypes=["Scene recognition"],
        license="cc-by-4.0",  # the film stills belong to their rights holders
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["image"],
        sample_creation="found",
        bibtex_citation=None,
        is_beta=True,
    )
    input_column_name: str = "image"
    label_column_name: str = "label"

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        ambiguous = self.dataset["test"].features["label"].names.index("ambiguous")
        for split in self.dataset:
            ds = self.dataset[split].filter(
                lambda label: label != ambiguous, input_columns="label"
            )
            self.dataset[split] = ds.select_columns(["image", "label"])
