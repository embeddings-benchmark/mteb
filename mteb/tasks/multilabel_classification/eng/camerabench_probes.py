from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

from mteb.abstasks import AbsTaskMultilabelClassification
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import (
    BIBTEX,
    REVISION,
    ROTATION,
    TRANSLATION,
    probe_splits,
)

_COMMON = {
    "reference": "https://arxiv.org/abs/2504.15376",
    "dataset": {"path": "syCen/CameraBench", "revision": REVISION},
    "type": "VideoMultilabelClassification",
    "category": "v2c",
    "eval_splits": ["test"],
    "eval_langs": ["eng-Latn"],
    "main_score": "lrap",
    "date": ("2025-04-21", "2025-04-21"),
    "domains": ["Web", "Entertainment"],
    "task_subtypes": ["Activity recognition"],
    "license": "cc-by-4.0",
    "annotations_creators": "expert-annotated",
    "dialect": [],
    "modalities": ["video"],
    "sample_creation": "found",
    "bibtex_citation": BIBTEX,
    "is_beta": True,
}


class CameraBenchRotationProbe(AbsTaskMultilabelClassification):
    metadata = TaskMetadata(
        name="CameraBenchRotationProbe",
        description=(
            "Predicting which camera rotations occur in a video clip (pan left/right, tilt up/down, "
            "roll clockwise/counterclockwise) from the public CameraBench release (GIF previews). A clip "
            "can have several rotation tags; clips without any are dropped. The release has a test split "
            "only, so train and test are split here by source video (a fixed hash, 40% / 60%)."
        ),
        **_COMMON,
    )
    evaluator_model = MultiOutputClassifier(estimator=LogisticRegression())
    input_column_name: str = "video"
    label_column_name: str = "label"
    max_fraction_of_documents_to_embed = None

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = probe_splits(self.dataset["test"], ROTATION, multilabel=True)


class CameraBenchTranslationProbe(AbsTaskMultilabelClassification):
    metadata = TaskMetadata(
        name="CameraBenchTranslationProbe",
        description=(
            "Predicting which camera translations occur in a video clip (dolly in/out, truck left/right, "
            "pedestal up/down) from the public CameraBench release (GIF previews). A clip can have several "
            "translation tags; clips without any are dropped. The release has a test split only, so train "
            "and test are split here by source video (a fixed hash, 40% / 60%)."
        ),
        **_COMMON,
    )
    evaluator_model = MultiOutputClassifier(estimator=LogisticRegression())
    input_column_name: str = "video"
    label_column_name: str = "label"
    max_fraction_of_documents_to_embed = None

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = probe_splits(self.dataset["test"], TRANSLATION, multilabel=True)
