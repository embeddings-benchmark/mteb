"""Shared pieces of the CameraBench tasks (annotations and clips come from the upstream repository)."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

from datasets import ClassLabel, DatasetDict, Sequence, Value, Video

if TYPE_CHECKING:
    from datasets import Dataset

REPO = "syCen/CameraBench"
REVISION = "659f73c8899d81ffebd85876e3cdd137435b5e1b"
TRAIN_FRACTION = 0.4  # share of source videos that go to the train split of a probe

BIBTEX = r"""
@misc{lin_understanding_2025,
  archiveprefix = {arXiv},
  author = {Lin, Zhiqiu and Cen, Siyuan and Jiang, Daniel and Karhade, Jay and Wang, Hewei and Mitra, Chancharik and Ling, Tiffany and Huang, Yuhan and Liu, Sifan and Chen, Mingyu and Zawar, Rushikesh and Bai, Xue and Du, Yilun and Gan, Chuang and Ramanan, Deva},
  eprint = {2504.15376},
  primaryclass = {cs.CV},
  title = {Towards Understanding Camera Motions in Any Video},
  url = {https://arxiv.org/abs/2504.15376},
  year = {2025},
}
"""

STEADINESS = ["no-shaking", "minimal-shaking", "unsteady", "very-unsteady"]
SPEED = ["regular-speed", "slow-speed", "fast-speed"]
ROTATION = ["pan-left", "pan-right", "tilt-up", "tilt-down", "roll-CW", "roll-CCW"]
TRANSLATION = [
    "dolly-in",
    "dolly-out",
    "truck-left",
    "truck-right",
    "pedestal-up",
    "pedestal-down",
]


def source_id(clip_path: str) -> str:
    """Source video of a clip: `videos/<source>.<segment>.<clip>.mp4`; a source may carry a `_start_end` window."""
    clip_id = clip_path.rsplit("/", 1)[-1].removesuffix(".mp4")
    return re.sub(r"_\d+_\d+$", "", clip_id.split(".")[0])


def in_train(source: str) -> bool:
    """Deterministic, source-grouped assignment of a clip to the train split."""
    return (
        int(hashlib.sha256(source.encode()).hexdigest()[:8], 16) / 2**32
        < TRAIN_FRACTION
    )


def pin_url(url: str) -> str:
    """Point a clip URL at the dataset revision instead of the moving `main`."""
    return url.replace("/resolve/main/", f"/resolve/{REVISION}/")


def probe_splits(ds: Dataset, tags: list[str], *, multilabel: bool) -> DatasetDict:
    """Turn the upstream test split into a train/test probe on one family of tags.

    The upstream release has a test split only, so clips are assigned to train or test by a hash of
    their source video: clips cut from one video never fall on both sides.

    Args:
        ds: The upstream split (columns `Video`, `labels`, `caption`, `path`).
        tags: The tags of the family to predict.
        multilabel: Keep clips with at least one tag and all of them (else exactly one tag, as a class).
    """
    family = set(tags)
    if multilabel:
        ds = ds.filter(
            lambda labels: any(t in family for t in labels), input_columns="labels"
        )
    else:
        ds = ds.filter(
            lambda labels: sum(t in family for t in labels) == 1, input_columns="labels"
        )

    def convert(row: dict) -> dict:
        found = [t for t in row["labels"] if t in family]
        return {
            "video": pin_url(row["Video"]),
            "source_id": source_id(row["path"]),
            "label": found if multilabel else found[0],
        }

    ds = ds.map(convert, remove_columns=["Video", "labels", "caption", "path"])
    ds = ds.cast_column("video", Video())
    ds = ds.cast_column(
        "label", Sequence(Value("string")) if multilabel else ClassLabel(names=tags)
    )
    train = ds.filter(in_train, input_columns="source_id")
    test = ds.filter(lambda sid: not in_train(sid), input_columns="source_id")
    return DatasetDict({"train": train, "test": test})
