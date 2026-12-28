#!/usr/bin/env python3
"""Build SentiMixHinglishClassification from the original SentiMix 2020 release.

Data: Patwa et al. (2020), "SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets",
https://zenodo.org/records/3974927, released under CC BY 4.0. Only the Hinglish part is used: the labels of the
Spanglish test set are not in the release.

The files are in CoNLL format, one token per line, so the text is the tokens joined by spaces.

Processing:
  - test: the released file was encoded as UTF-8 twice ("ðŸ˜…" for an emoji), which is reversed
  - all: user mentions are replaced by @USER and links by HTTPURL
  - all: drop tweets without any word left after that, and tweets whose normalised text occurs earlier in the split
  - train and validation: drop tweets whose normalised text occurs in a later split (validation, test)

Usage:
  uv run python scripts/data/sentimix_hinglish/create_data.py --output-dir out/
  hf auth login  # pushing needs a token with write access
  uv run python scripts/data/sentimix_hinglish/create_data.py --repo-id <org>/SentiMixHinglishClassification --push
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

URL = "https://zenodo.org/api/records/3974927/files/Semeval_2020_task9_data.zip/content"
SHA256 = "69509f1764ce24235fa2f64dec0b5f5e3f5ff7e9a484f3b6315264d8d978ec6d"
FOLDER = "Semeval_2020_task9_data/Hinglish"
FILES = {
    "train": "Hinglish_train_14k_split_conll.txt",
    "validation": "Hinglish_dev_3k_split_conll.txt",
    "test": "Hinglish_test_unalbelled_conll_updated.txt",
}
GOLD_FILE = "Hinglish_test_labels.txt"
N_TWEETS = {"train": 14000, "validation": 3000, "test": 3000}
LABELS = ["negative", "neutral", "positive"]

# The tokeniser split "@a_b" into "@ a _ b" and "@_a" into "@_ a". A handle that ends in "_" can't be told apart from
# one that continues, so the word after it is masked too.
MENTION = re.compile(r"@[ _]*\w+(?: _+(?: \w+)?)*")
# "https // t . co / id", also without the dot or the spaces in "t.co", and cut off at any point by "…"
LINK = re.compile(
    r"https?(?: ?//(?: (?:tco|t co|\w+(?: \. \w+)+|\w+(?= ?…)|t(?: \.)?))?(?: /(?: [A-Za-z0-9]+)?)*)?(?: ?…)?"
)


def download(path: Path | None) -> zipfile.ZipFile:
    if path is not None:
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=300) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Checksum mismatch ({digest}): the source zip has changed")
    return zipfile.ZipFile(io.BytesIO(data))


def undo_double_encoding(text: str) -> str:
    """Reverse UTF-8 bytes that were read as Windows-1252 and encoded again. Fails on text that was not."""
    # Windows-1252 leaves five bytes undefined, which were kept as the code point of the same value
    undefined = {0x81, 0x8D, 0x8F, 0x90, 0x9D}
    return b"".join(
        bytes([ord(char)]) if ord(char) in undefined else char.encode("cp1252")
        for char in text
    ).decode("utf-8")


def clean(tokens: list[str]) -> str:
    text = " ".join(" ".join(tokens).split())
    text = MENTION.sub("@USER", text)
    return LINK.sub("HTTPURL", text)


def read_tweets(text: str, name: str) -> list[tuple[str, str | None, str]]:
    """Return (id, label, text) per tweet. The label is None in the test file."""
    tweets = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        meta, *tokens = [line.split("\t") for line in block.split("\n")]
        if meta[0] != "meta" or any(len(token) != 2 for token in tokens):
            raise ValueError(f"{name}: unexpected format in {block[:80]!r}")
        label = meta[2] if len(meta) > 2 else None
        tweets.append((meta[1], label, clean([token for token, _ in tokens])))
    return tweets


def normalise(text: str) -> str:
    text = text.lower().replace("@user", " ").replace("httpurl", " ")
    return " ".join(text.split())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--zip", type=Path, help="use this copy of the source zip")
    parser.add_argument("--repo-id", help="Hub dataset repository")
    parser.add_argument(
        "--push", action="store_true", help="push the dataset to --repo-id"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="also write the splits as parquet files here"
    )
    args = parser.parse_args()
    if args.push and not args.repo_id:
        parser.error("--push needs --repo-id")

    archive = download(args.zip)
    rows = {}
    for split, name in FILES.items():
        text = archive.read(f"{FOLDER}/{name}").decode("utf-8")
        if split == "test":
            text = undo_double_encoding(text)
        rows[split] = read_tweets(text, name)
        if len(rows[split]) != N_TWEETS[split]:
            raise ValueError(f"{name}: found {len(rows[split])} tweets")

    gold_lines = archive.read(f"{FOLDER}/{GOLD_FILE}").decode("utf-8").split()
    gold = dict(line.split(",") for line in gold_lines[1:])
    if {tweet_id for tweet_id, _, _ in rows["test"]} != gold.keys():
        raise ValueError("The test tweets and the gold labels do not match")
    rows["test"] = [(i, gold[i], text) for i, _, text in rows["test"]]

    features = Features({"text": Value("string"), "label": ClassLabel(names=LABELS)})
    splits = {}
    later: set[str] = set()
    for split in ("test", "validation", "train"):
        seen: set[str] = set()
        texts, labels = [], []
        dropped: Counter[str] = Counter()
        for _, label, text in rows[split]:
            key = normalise(text)
            if not re.search(r"\w", key):
                dropped["no words"] += 1
            elif key in later:
                dropped["also in a later split"] += 1
            elif key in seen:
                dropped["duplicate"] += 1
            else:
                texts.append(text)
                labels.append(LABELS.index(str(label)))  # fails on an unknown label
            seen.add(key)
        later |= seen
        splits[split] = Dataset.from_dict(
            {"text": texts, "label": labels}, features=features
        )
        counts = Counter(labels)
        print(
            f"{split}: {len(rows[split])} tweets, dropped {dict(dropped)} -> {len(texts)}: "
            + ", ".join(f"{name} {counts[i]}" for i, name in enumerate(LABELS))
        )
    dataset = DatasetDict({split: splits[split] for split in FILES})

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for split, ds in dataset.items():
            ds.to_parquet(args.output_dir / f"{split}.parquet")
    if args.push:
        dataset.push_to_hub(args.repo_id)


if __name__ == "__main__":
    main()
