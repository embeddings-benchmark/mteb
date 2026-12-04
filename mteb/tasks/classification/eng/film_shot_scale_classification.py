from typing import Any

from datasets import DatasetDict, load_dataset

from mteb.abstasks import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import in_train


class FilmShotScaleProbe(AbsTaskClassification):
    metadata = TaskMetadata(
        name="FilmShotScaleProbe",
        description=(
            "Classifying the shot scale of a film still (detail, close up, medium close up, medium shot, "
            "full shot, long shot, extreme long shot) from the 'What a Shot!' dataset of film-grab.com "
            "frames. Only the 863 hand-labelled frames of the test split are used, minus the 4 left "
            "'ambiguous'. The upstream train split is not usable (its images are paths on the author's "
            "machine, not embedded), so the labelled frames are divided here into train and test by a "
            "fixed hash (40% / 60%)."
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

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        # Load the test split only: the train split holds no image data and is much larger.
        ds = load_dataset(
            self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            split="test",
        )
        ambiguous = ds.features["label"].names.index("ambiguous")
        ds = ds.filter(lambda label: label != ambiguous, input_columns="label")
        ds = ds.select_columns(["image", "label"])
        self.dataset = DatasetDict(
            {
                "train": ds.filter(lambda _, i: in_train(str(i)), with_indices=True),
                "test": ds.filter(lambda _, i: not in_train(str(i)), with_indices=True),
            }
        )
        self.data_loaded = True
