from __future__ import annotations

import json
import pathlib
from typing import Any

from datasets import ClassLabel, Dataset, DatasetDict, Video
from huggingface_hub import hf_hub_download

from mteb._hf_archives import extract_zip_members, list_zip_members
from mteb.abstasks import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import in_train

_REPO = "Yuwen2024/ACaM-Bench"
_REVISION = "416a728dba34db8a51079c7ee4465276f8236f21"


def _rows(annotations: str) -> list[dict]:
    path = hf_hub_download(_REPO, annotations, repo_type="dataset", revision=_REVISION)
    with pathlib.Path(path).open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    rows = [
        {"path": r["image"], "label": r["camera movement"][0], "source": r["source"]}
        for r in records
        if len(r["camera movement"]) == 1
    ]
    # A clip can come with several questions. Keep it once, so that it is encoded once and cannot sit in
    # both splits, and drop the clips whose questions name different movements (a single label is
    # ambiguous for them).
    labels: dict[str, set[str]] = {}
    for row in rows:
        labels.setdefault(row["path"], set()).add(row["label"])
    seen: set[str] = set()
    unique = []
    for row in rows:
        if len(labels[row["path"]]) == 1 and row["path"] not in seen:
            seen.add(row["path"])
            unique.append(row)
    return unique


class ACaMBenchMovementProbe(AbsTaskClassification):
    metadata = TaskMetadata(
        name="ACaMBenchMovementProbe",
        description=(
            "Classifying the atomic camera movement of a video clip into 17 classes (static, push in, "
            "pull out, pan, tilt, trucking, pedestal, roll, zoom, arc, tracking) from ACaM-Bench. The "
            "label is the correct option of each multiple-choice question. The real clips available in the "
            "upstream archive (517 clips: the MotionBench, FavorBench and self-collected clips of the "
            "1,464 test questions, each clip once and without the 14 clips whose questions name different movements) are split into train and test by source video with a fixed hash (40% / 60%); the "
            "`synthetic` split (clips generated with Veo 3.1) is a distribution-shift test for the same "
            "classes and is trained on the real train split. The clips that upstream took from CameraBench, "
            "ShotBench and CineTechBench are not in its archive and are left out, so this task does not "
            "overlap with the CameraBench and ShotBench probes."
        ),
        reference="https://arxiv.org/abs/2607.03043",
        dataset={"path": _REPO, "revision": _REVISION},
        type="VideoClassification",
        category="v2c",
        eval_splits=["test", "synthetic"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2026-07-03", "2026-07-03"),
        domains=["Entertainment", "Web"],
        task_subtypes=["Activity recognition"],
        license="cc-by-nc-sa-4.0",  # source-video rights stay with the original owners
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["video"],
        sample_creation="multiple",
        bibtex_citation=r"""
@misc{tan_natural_2026,
  archiveprefix = {arXiv},
  author = {Tan, Yuwen and Huang, Joey and Huang, Jin and Li, Haoxiang and Gong, Boqing},
  eprint = {2607.03043},
  primaryclass = {cs.CV},
  title = {Natural Language Camera Movement Understanding},
  url = {https://arxiv.org/abs/2607.03043},
  year = {2026},
}
""",
        is_beta=True,
    )
    max_fraction_of_documents_to_embed = None
    input_column_name = "video"
    label_column_name: str = "label"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        # The real-video archive holds only the MotionBench, FavorBench and self-collected clips; the
        # clips taken from CameraBench, ShotBench and CineTechBench are not redistributed in it.
        in_archive = set(list_zip_members(_REPO, _REVISION, "real_videos.zip"))
        real = [r for r in _rows("real_video_test.jsonl") if r["path"] in in_archive]
        names = sorted({r["label"] for r in real})
        synthetic = [r for r in _rows("syn_video_test.jsonl") if r["label"] in names]

        def key(row: dict) -> str:  # clips cut from one source video stay on one side
            return row["path"].rsplit("/", 1)[-1].split(".")[0]

        parts = {
            "train": [r for r in real if in_train(key(r))],
            "test": [r for r in real if not in_train(key(r))],
            "synthetic": synthetic,
        }
        archives = {
            "train": "real_videos.zip",
            "test": "real_videos.zip",
            "synthetic": "syn_videos.zip",
        }
        dataset = {}
        for split, part in parts.items():
            paths = extract_zip_members(
                _REPO, _REVISION, archives[split], sorted({r["path"] for r in part})
            )
            ds = Dataset.from_dict(
                {
                    "video": [paths[r["path"]] for r in part],
                    "label": [r["label"] for r in part],
                }
            )
            dataset[split] = ds.cast_column(
                "label", ClassLabel(names=names)
            ).cast_column("video", Video())
        self.dataset = DatasetDict(dataset)
        self.data_loaded = True
