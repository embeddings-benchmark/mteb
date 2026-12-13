#!/usr/bin/env python3
"""Build a stratified image+audio classification dataset from blanchon/ADVANCE.

`blanchon/ADVANCE` has 5,075 paired aerial images and geotagged field audio
recordings across 13 land-cover scene classes. This script splits by source
audio recording before sampling, so augmented siblings never cross train/test,
then samples up to `--max-per-class` rows per class in each split.

Usage:
  export HF_TOKEN=...
  uv run python scripts/data/advance_classification/create_data.py \
      --repo-id mteb/ADVANCE-classification \
      --push
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path
import random

from datasets import Audio, Dataset, DatasetDict, Sequence, load_dataset
from huggingface_hub import create_repo

_SOURCE = "blanchon/ADVANCE"


def _single_audio(
    audio: dict[str, object] | list[dict[str, object]],
) -> dict[str, object]:
    """Flatten the source dataset's singleton audio sequence into one audio item."""
    if isinstance(audio, list):
        if len(audio) != 1:
            raise ValueError(f"Expected one audio file per row, found {len(audio)}")
        audio = audio[0]
    return audio


def _recording_id(audio: dict[str, object] | list[dict[str, object]]) -> str:
    """Return the ADVANCE source recording ID from its audio filename."""
    audio = _single_audio(audio)
    path = audio.get("path")
    if not isinstance(path, str):
        raise ValueError(f"Expected an audio source path, found {path!r}")
    recording_id = Path(path).stem[:5]
    if len(recording_id) != 5 or not recording_id.isdigit():
        raise ValueError(f"Unexpected ADVANCE audio filename: {path!r}")
    return recording_id


def group_stratified_split(
    ds: Dataset,
    label_col: str,
    group_col: str,
    test_size: float,
    seed: int,
) -> tuple[Dataset, Dataset]:
    """Split recordings within each label, keeping every recording in one split."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    by_label: dict[object, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    group_labels: dict[str, object] = {}
    for idx, (label, group) in enumerate(
        zip(ds[label_col], ds[group_col], strict=True)
    ):
        if group in group_labels and group_labels[group] != label:
            raise ValueError(f"Recording {group!r} has multiple labels")
        group_labels[group] = label
        by_label[label][group].append(idx)

    rng = random.Random(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for label in sorted(by_label):
        groups = list(by_label[label])
        if len(groups) < 2:
            raise ValueError(
                f"Label {label!r} has fewer than two recordings; cannot split it"
            )
        rng.shuffle(groups)
        n_test_groups = min(max(round(len(groups) * test_size), 1), len(groups) - 1)
        test_groups = set(groups[:n_test_groups])
        for group, indices in by_label[label].items():
            target = test_indices if group in test_groups else train_indices
            target.extend(indices)

    train_indices.sort()
    test_indices.sort()
    return ds.select(train_indices), ds.select(test_indices)


def stratified_sample(
    ds: Dataset, label_col: str, max_per_class: int, seed: int
) -> Dataset:
    """Select up to `max_per_class` rows per class deterministically."""
    if max_per_class <= 0:
        return ds
    rng = random.Random(seed)
    by_label: dict[object, list[int]] = defaultdict(list)
    for idx, label in enumerate(ds[label_col]):
        by_label[label].append(idx)

    selected: list[int] = []
    for label in sorted(by_label):
        idxs = by_label[label]
        if len(idxs) > max_per_class:
            idxs = rng.sample(idxs, max_per_class)
        selected.extend(idxs)
    selected.sort()
    return ds.select(selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="mteb/ADVANCE-classification")
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/advance_cls_mteb"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    ds = load_dataset(_SOURCE, split="train")
    ds = ds.select_columns(["image", "audio", "label"])
    audio_feature = ds.features["audio"]
    audio_feature = (
        Sequence(Audio(decode=False))
        if isinstance(audio_feature, Sequence)
        else Audio(decode=False)
    )
    ds = ds.cast_column("audio", audio_feature)
    audio_items = [_single_audio(audio) for audio in ds["audio"]]
    recording_ids = [_recording_id(audio) for audio in audio_items]
    ds = ds.remove_columns("audio").add_column("audio", audio_items)
    ds = ds.cast_column("audio", Audio(decode=True))
    ds = ds.add_column("recording_id", recording_ids)
    train, test = group_stratified_split(
        ds, "label", "recording_id", args.test_size, args.seed
    )
    train = stratified_sample(train, "label", args.max_per_class, args.seed)
    test = stratified_sample(test, "label", args.max_per_class, args.seed + 1)
    splits = DatasetDict({"train": train, "test": test})
    print(
        f"Prepared train={len(train)} rows/{len(set(train['recording_id']))} recordings, "
        f"test={len(test)} rows/{len(set(test['recording_id']))} recordings, "
        f"across {len(set(ds['label']))} classes"
    )

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("Set HF_TOKEN to push")
        create_repo(args.repo_id, repo_type="dataset", token=token, exist_ok=True)
        commit = splits.push_to_hub(args.repo_id, token=token)
        print(f"Pushed {args.repo_id} at revision {commit.oid}")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        splits.save_to_disk(args.out_dir)
        print(f"Saved train/test splits locally to {args.out_dir}")


if __name__ == "__main__":
    main()
