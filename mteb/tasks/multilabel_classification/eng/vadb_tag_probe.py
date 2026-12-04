from __future__ import annotations

import hashlib
import json
import pathlib
from collections import defaultdict
from typing import Any

from datasets import Dataset, DatasetDict, Sequence, Value, Video
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

from mteb._hf_archives import extract_zip_members, list_zip_members
from mteb.abstasks import AbsTaskMultilabelClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REPO = "BestiVictoryLab/VADB"
_REVISION = "4f97d158f6265c0bdd1a36ed5c6f258f29c4b5e3"
_N_VIDEOS = 800  # the archive is 46 GB: only this many clips are read from it
_TRAIN_FRACTION = 0.4
# Objective cinematography tags of VADB that occur in at least 100 clips ("Framing Composition" and
# "Back-Side Light" are too rare to learn).
_TAGS = [
    "White (Neutral) Light",
    "Top Light",
    "Single Light Source",
    "Soft Light",
    "Centered Composition",
    "Hard Light",
    "Medium Speed Motion",
    "Multiple Light Sources",
    "Side Light",
    "Warm Light",
    "Slow Motion",
    "Front-Side Light",
    "Push-in Shot",
    "Back Light",
    "Moving Shot",
    "Pan Shot",
    "Follow Shot",
    "Asymmetrical Composition",
    "Diffused Light",
    "Pull-back Shot",
    "Leading Lines Composition Composition",
    "Colored Light",
    "Front Light",
    "Rule of Thirds Composition",
    "Bottom Light",
    "Cool Light",
    "Jib Up Shot",
    "Dual Light Sources",
    "Jib Down Shot",
    "Fast Motion",
    "Symmetrical Composition",
]


def _unit(key: str, salt: str) -> float:
    return int(hashlib.sha256(f"{salt}-{key}".encode()).hexdigest()[:8], 16) / 2**32


class VADBTagProbe(AbsTaskMultilabelClassification):
    metadata = TaskMetadata(
        name="VADBTagProbe",
        description=(
            "Predicting the objective cinematography tags of a film or advertisement clip (light type "
            "and direction, composition, camera motion and speed: 31 tags) from the Video Aesthetic "
            "Database VADB. A clip can carry several tags. A fixed sample of 800 of the 7,881 released "
            "clips with at least one tag is read from the 46 GB archive of the upstream repository "
            "and split into train and test by a hash of the clip (40% / 60%)."
        ),
        reference="https://arxiv.org/abs/2510.25238",
        dataset={"path": _REPO, "revision": _REVISION},
        type="VideoMultilabelClassification",
        category="v2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="lrap",
        date=("2025-10-29", "2025-10-29"),
        domains=["Entertainment", "Web"],
        task_subtypes=["Activity recognition"],
        license="cc-by-nc-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["video"],
        sample_creation="found",
        bibtex_citation=r"""
@misc{qiao_vadb_2025,
  archiveprefix = {arXiv},
  author = {Qiao, Qianqian and Zheng, DanDan and Bo, Yihang and Peng, Bao and Huang, Heng and Jiang, Longteng and Wang, Huaye and Chen, Jingdong and Zhou, Jun and Jin, Xin},
  eprint = {2510.25238},
  primaryclass = {cs.CV},
  title = {VADB: A Large-Scale Video Aesthetic Database with Professional and Multi-Dimensional Annotations},
  url = {https://arxiv.org/abs/2510.25238},
  year = {2025},
}
""",
        is_beta=True,
    )
    evaluator_model = MultiOutputClassifier(estimator=LogisticRegression())
    input_column_name: str = "video"
    label_column_name: str = "label"
    max_fraction_of_documents_to_embed = None

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        tags_file = hf_hub_download(
            _REPO, "merged_comment_tag.json", repo_type="dataset", revision=_REVISION
        )
        with pathlib.Path(tags_file).open(encoding="utf-8") as f:
            records = json.load(f)["tag"]
        tags_of: dict[str, set[str]] = defaultdict(set)
        for record in records:
            if record["caption_tag"] in _TAGS:
                tags_of[record["video_id"]].add(record["caption_tag"])

        # Only 7,881 of the 10,490 clips are released; match tag records to the archive's file names.
        members = {
            m.rsplit("/", 1)[-1].removesuffix(".mp4"): m
            for m in list_zip_members(_REPO, _REVISION, "VADB.zip")
            if m.endswith(".mp4")
        }
        usable = sorted(v for v in tags_of if v in members)
        chosen = sorted(usable, key=lambda v: _unit(v, "sample"))[:_N_VIDEOS]
        paths = extract_zip_members(
            _REPO, _REVISION, "VADB.zip", [members[v] for v in chosen], remote=True
        )

        parts: dict[str, list[str]] = {"train": [], "test": []}
        for video_id in sorted(chosen):
            split = "train" if _unit(video_id, "split") < _TRAIN_FRACTION else "test"
            parts[split].append(video_id)
        self.dataset = DatasetDict(
            {
                split: Dataset.from_dict(
                    {
                        "video": [paths[members[v]] for v in ids],
                        "label": [sorted(tags_of[v]) for v in ids],
                    }
                )
                .cast_column("video", Video())
                .cast_column("label", Sequence(Value("string")))
                for split, ids in parts.items()
            }
        )
        self.data_loaded = True
