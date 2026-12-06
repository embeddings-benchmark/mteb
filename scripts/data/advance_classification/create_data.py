#!/usr/bin/env python3
"""Build a stratified image+audio classification dataset from blanchon/ADVANCE.

`blanchon/ADVANCE` has 5,075 1:1 paired aerial images (512x512) and geotagged
field audio recordings across 13 land-cover scene classes. This script samples
up to `--max-per-class` examples per class (stratified by `label`) and pushes
a `test` split with columns `image`, `audio`, and `label`.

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

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import create_repo

_SOURCE = "blanchon/ADVANCE"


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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/advance_cls_mteb"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    ds = load_dataset(_SOURCE, split="train")
    ds = ds.select_columns(["image", "audio", "label"])
    ds = stratified_sample(ds, "label", args.max_per_class, args.seed)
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
