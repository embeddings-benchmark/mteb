#!/usr/bin/env python3
"""Build TurkishOffensiveLanguageClassification from the original OffensEval-TR 2020 release.

Data: Çöltekin (2020), "A Corpus of Turkish Offensive Language on Social Media", LREC 2020,
https://coltekin.github.io/offensive-turkish/. The annotations are released under CC-BY 2.0.

The zip holds the Turkish training set of OffensEval 2020 (31,756 tweets) and its test set with
gold labels (3,528 tweets). User mentions are already replaced by @USER. The files have no quoting,
so every line is split at tabs (the gold labels at a comma), as the README in the zip recommends.

Processing:
  - train: drop exact duplicate tweets, and tweets whose normalised text also occurs in the test set
  - test: stratified sample of 2,048 tweets (seed 42)
  - labels: NOT -> 0, OFF -> 1

Usage:
  uv run python scripts/data/turkish_offensive_language/create_data.py --output-dir out/
  hf auth login  # pushing needs a token with write access
  uv run python scripts/data/turkish_offensive_language/create_data.py \
      --repo-id <org>/TurkishOffensiveLanguageClassification --push
"""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

URL = "https://coltekin.github.io/offensive-turkish/offenseval2020-turkish.zip"
SHA256 = "7977e96255dbc9b8d14893f1b14cbe3dec53c70358503c062c5a59720ec9c2f2"
TRAIN_FILE = (
    "offenseval2020-turkish/offenseval-tr-training-v1/offenseval-tr-training-v1.tsv"
)
TEST_FILE = (
    "offenseval2020-turkish/offenseval-tr-testset-v1/offenseval-tr-testset-v1.tsv"
)
GOLD_FILE = (
    "offenseval2020-turkish/offenseval-tr-testset-v1/offenseval-tr-labela-v1.tsv"
)
LABELS = ["NOT", "OFF"]
TEST_SIZE = 2048
SEED = 42


def download() -> zipfile.ZipFile:
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Checksum mismatch ({digest}): the source zip has changed")
    return zipfile.ZipFile(io.BytesIO(data))


def read_rows(
    archive: zipfile.ZipFile,
    name: str,
    sep: str,
    n_fields: int,
    header: list[str] | None = None,
) -> list[list[str]]:
    text = archive.read(name).decode("utf-8-sig")
    lines = [line.rstrip("\r") for line in text.split("\n") if line.strip()]
    if header is not None:
        if lines[0].split(sep) != header:
            raise ValueError(f"{name}: unexpected header {lines[0]!r}")
        lines = lines[1:]
    rows = [line.split(sep) for line in lines]
    bad = [row for row in rows if len(row) != n_fields]
    if bad:
        raise ValueError(
            f"{name}: {len(bad)} lines without {n_fields} fields, e.g. {bad[0]}"
        )
    return rows


def normalise(text: str) -> str:
    """Lowercase with Turkish rules (I -> ı, İ -> i), drop @USER and collapse whitespace."""
    text = text.replace("I", "ı").replace("İ", "i").lower().replace("@user", " ")
    return " ".join(text.split())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo-id",
        help="Hub dataset repository, e.g. org/TurkishOffensiveLanguageClassification",
    )
    parser.add_argument(
        "--push", action="store_true", help="push the dataset to --repo-id"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="also write the splits as parquet files here"
    )
    args = parser.parse_args()
    if args.push and not args.repo_id:
        parser.error("--push needs --repo-id")

    archive = download()
    train = read_rows(archive, TRAIN_FILE, "\t", 3, header=["id", "tweet", "subtask_a"])
    test = read_rows(archive, TEST_FILE, "\t", 2, header=["id", "tweet"])
    gold = dict(read_rows(archive, GOLD_FILE, ",", 2))
    if len(gold) != len(test) or {tweet_id for tweet_id, _ in test} != gold.keys():
        raise ValueError("The test tweets and the gold labels do not match")

    test_texts = [text for _, text in test]
    test_labels = [gold[tweet_id] for tweet_id, _ in test]
    in_test = {normalise(text) for text in test_texts}

    seen: set[str] = set()
    train_texts, train_labels = [], []
    duplicates = overlaps = 0
    for _, text, label in train:
        if text in seen:
            duplicates += 1
        elif normalise(text) in in_test:
            overlaps += 1
        else:
            train_texts.append(text)
            train_labels.append(label)
        seen.add(text)
    print(
        f"train: {len(train)} tweets, dropped {duplicates} duplicates and {overlaps} that also occur "
        f"in the test set -> {len(train_texts)}"
    )

    features = Features({"text": Value("string"), "label": ClassLabel(names=LABELS)})

    def to_dataset(texts: list[str], labels: list[str]) -> Dataset:
        ids = [LABELS.index(label) for label in labels]  # fails on an unexpected label
        return Dataset.from_dict({"text": texts, "label": ids}, features=features)

    test_sample = to_dataset(test_texts, test_labels).train_test_split(
        test_size=TEST_SIZE, stratify_by_column="label", seed=SEED
    )["test"]
    print(f"test: {len(test)} tweets, stratified sample of {len(test_sample)}")
    dataset = DatasetDict(
        {"train": to_dataset(train_texts, train_labels), "test": test_sample}
    )

    for split, ds in dataset.items():
        counts = Counter(ds["label"])
        print(
            f"{split}: {len(ds)} tweets, "
            + ", ".join(f"{LABELS[k]} {counts[k]}" for k in sorted(counts))
        )

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for split, ds in dataset.items():
            ds.to_parquet(args.output_dir / f"{split}.parquet")
    if args.push:
        dataset.push_to_hub(args.repo_id)


if __name__ == "__main__":
    main()
