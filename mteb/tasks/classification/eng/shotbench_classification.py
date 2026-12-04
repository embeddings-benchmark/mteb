from __future__ import annotations

from typing import Any

from datasets import ClassLabel, Dataset, DatasetDict, Image, Video

from mteb._hf_archives import extract_tar_members
from mteb.abstasks import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import in_train
from mteb.tasks.classification.eng._shotbench import (
    BIBTEX,
    REPO,
    REVISION,
    labelled_rows,
)


def _probe(
    category: str, archive: str, media_column: str, cast: Video | Image
) -> DatasetDict:
    """Build a train/test probe from one ShotBench dimension.

    ShotBench has a test split only, so rows are assigned to train or test by a hash of their media
    file (a fixed 40% / 60% split).
    """
    rows = labelled_rows(category)
    paths = extract_tar_members(REPO, REVISION, archive, [r["path"] for r in rows])
    names = sorted({r["label"] for r in rows})
    splits = {"train": [], "test": []}
    for row in rows:
        splits["train" if in_train(row["path"]) else "test"].append(row)
    out = {}
    for split, part in splits.items():
        ds = Dataset.from_dict(
            {
                media_column: [paths[r["path"]] for r in part],
                "label": [r["label"] for r in part],
            }
        )
        out[split] = ds.cast_column("label", ClassLabel(names=names)).cast_column(
            media_column, cast
        )
    return DatasetDict(out)


class ShotBenchMovementProbe(AbsTaskClassification):
    metadata = TaskMetadata(
        name="ShotBenchMovementProbe",
        description=(
            "Classifying the camera movement of a film clip (push in, pull out, pan, tilt, boom, "
            "move left/right, static shot) from the ShotBench camera-movement questions. The label is "
            "the correct option of each question; answers that list several movements and classes "
            "with fewer than 10 clips are dropped (11 classes remain). ShotBench has a test split only, "
            "so train and test are split here by a hash of the clip (40% / 60%). The clips come from "
            "the `videos.tar` archive of the upstream repository."
        ),
        reference="https://arxiv.org/abs/2506.21356",
        dataset={"path": REPO, "revision": REVISION},
        type="VideoClassification",
        category="v2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-06-26", "2025-06-26"),
        domains=["Entertainment", "Web"],
        task_subtypes=["Activity recognition"],
        license="apache-2.0",  # per the dataset card; the film footage itself belongs to its rights holders
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["video"],
        sample_creation="found",
        bibtex_citation=BIBTEX,
        is_beta=True,
    )
    max_fraction_of_documents_to_embed = None
    input_column_name = "video"
    label_column_name: str = "label"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _probe("camera movement", "videos.tar", "video", Video())
        self.data_loaded = True


def _still_metadata(name: str, dimension: str, classes: str) -> TaskMetadata:
    return TaskMetadata(
        name=name,
        description=(
            f"Classifying the {dimension} of a film still ({classes}) from the ShotBench questions on "
            f"that dimension. The label is the correct option of each question; answers that list "
            "several terms and classes with fewer than 10 stills are dropped. ShotBench has a test "
            "split only, so train and test are split here by a hash of the image (40% / 60%). The "
            "stills come from the `images.tar` archive of the upstream repository."
        ),
        reference="https://arxiv.org/abs/2506.21356",
        dataset={"path": REPO, "revision": REVISION},
        type="ImageClassification",
        category="i2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-06-26", "2025-06-26"),
        domains=["Entertainment", "Web"],
        task_subtypes=["Scene recognition"],
        license="apache-2.0",  # per the dataset card; the film stills belong to their rights holders
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["image"],
        sample_creation="found",
        bibtex_citation=BIBTEX,
        is_beta=True,
    )


class _ShotBenchStillProbe(AbsTaskClassification):
    category: str
    input_column_name: str = "image"
    label_column_name: str = "label"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _probe(self.category, "images.tar", "image", Image())
        self.data_loaded = True


class ShotBenchShotSizeProbe(_ShotBenchStillProbe):
    category = "shot size"
    metadata = _still_metadata(
        "ShotBenchShotSizeProbe",
        "shot size",
        "extreme wide to extreme close up",
    )


class ShotBenchFramingProbe(_ShotBenchStillProbe):
    category = "shot framing"
    metadata = _still_metadata(
        "ShotBenchFramingProbe",
        "shot framing",
        "single, two shot, over the shoulder, insert, ...",
    )


class ShotBenchAngleProbe(_ShotBenchStillProbe):
    category = "camera angle"
    metadata = _still_metadata(
        "ShotBenchAngleProbe",
        "camera angle",
        "aerial, overhead, high, low, dutch",
    )


class ShotBenchLensProbe(_ShotBenchStillProbe):
    category = "lens size"
    metadata = _still_metadata(
        "ShotBenchLensProbe",
        "lens size",
        "ultra wide / fisheye, wide, medium, long lens",
    )


class ShotBenchCompositionProbe(_ShotBenchStillProbe):
    category = "composition"
    metadata = _still_metadata(
        "ShotBenchCompositionProbe",
        "composition",
        "balanced, centre, left heavy, right heavy, symmetrical, short side",
    )
