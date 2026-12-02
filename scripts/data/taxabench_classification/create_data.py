#!/usr/bin/env python3
"""Build a stratified image+audio classification dataset from MVRL/TaxaBench-8k.

TaxaBench-8k (~8.81k rows) pairs ground-level species images, audio recordings,
satellite imagery, location, text, and environmental features. This script
extracts `image`, `audio`, and `label` (taxonomic species), filters out rows
with missing media or rare classes (< `--min-per-class`), caps each class at
`--max-per-class` (stratified), and pushes a `test` split.

Usage:
  export HF_TOKEN=...
  uv run python scripts/data/taxabench_classification/create_data.py \
      --repo-id mteb/TaxaBench-8k-classification \
      --push
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path
import random

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import create_repo

_SOURCE = "MVRL/TaxaBench-8k"


def stratified_filter_and_sample(
    ds: Dataset,
    *,
    label_col: str,
    min_per_class: int,
    max_per_class: int,
    seed: int,
) -> Dataset:
    """Keep classes with >= `min_per_class` rows and cap at `max_per_class`."""
    rng = random.Random(seed)
    by_label: dict[object, list[int]] = defaultdict(list)
    for idx, label in enumerate(ds[label_col]):
        if label is not None:
            by_label[label].append(idx)

    selected: list[int] = []
    for label in sorted(by_label, key=str):
        idxs = by_label[label]
        if len(idxs) < min_per_class:
            continue
        if max_per_class > 0 and len(idxs) > max_per_class:
            idxs = rng.sample(idxs, max_per_class)
        selected.extend(idxs)
    selected.sort()
    return ds.select(selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="mteb/TaxaBench-8k-classification")
    parser.add_argument("--split", default="test")
    parser.add_argument("--image-col", default="image")
    parser.add_argument("--audio-col", default="audio")
    parser.add_argument("--label-col", default="species")
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--max-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/taxabench_cls_mteb"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    ds = load_dataset(_SOURCE, split=args.split)
    for col in (args.image_col, args.audio_col, args.label_col):
        if col not in ds.column_names:
            raise SystemExit(
                f"Column {col!r} not found in {_SOURCE} ({args.split}). "
                f"Available columns: {ds.column_names}"
            )

    ds = ds.select_columns([args.image_col, args.audio_col, args.label_col])
    if args.image_col != "image":
        ds = ds.rename_column(args.image_col, "image")
    if args.audio_col != "audio":
        ds = ds.rename_column(args.audio_col, "audio")
    if args.label_col != "label":
        ds = ds.rename_column(args.label_col, "label")

    ds = ds.filter(
        lambda row: row["image"] is not None
        and row["audio"] is not None
        and row["label"] is not None
    )
    ds = stratified_filter_and_sample(
        ds,
        label_col="label",
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    print(f"Prepared {len(ds)} rows across {len(set(ds['label']))} classes")

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("Set HF_TOKEN to push")
        create_repo(args.repo_id, repo_type="dataset", token=token, exist_ok=True)
        DatasetDict({"test": ds}).push_to_hub(args.repo_id, token=token)
        print(f"Pushed {args.repo_id}. Pin the commit SHA in TaskMetadata.")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(args.out_dir / "test")
        print(f"Saved locally to {args.out_dir / 'test'}")


if __name__ == "__main__":
    main()
