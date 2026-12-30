#!/usr/bin/env python3
"""Build IndicLangClassification.v2 from the original Bhasha-Abhijnaanam release.

Data: Madhani et al. (2023), "Bhasa-Abhijnaanam: Native-script and romanized Language Identification for 22 Indic
languages", https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam, released under CC0 1.0. Only the
native-script sentences are used, as in v1.

v1 looked up "Perso - Arabic", "Meetei - Mayek" and "Ol - Chiki", but the source writes these names without spaces, so
five of the 24 language-script pairs were empty: kas_Arab, mni_Mtei, sat_Olck, snd_Arab and urd_Arab.

Processing:
  - drop texts of 3 characters or fewer, repeated texts, and texts that occur in more than one language
  - split each pair like v1: 70% test, at most 2048 texts, and the rest is train

Usage:
  uv run python scripts/data/indic_lang_classification/create_data.py --output-dir out/
  hf auth login  # pushing needs a token with write access
  uv run python scripts/data/indic_lang_classification/create_data.py --repo-id <org>/<name> --push
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from datasets import (
    ClassLabel,
    Dataset,
    DatasetDict,
    Features,
    Value,
    concatenate_datasets,
)
from huggingface_hub import hf_hub_download

SOURCE = "ai4bharat/Bhasha-Abhijnaanam"
REVISION = "c54a95d9b9d62c891a03bd5da60715df7176b097"

PAIRS = {
    ("Assamese", "Bengali"): "asm_Beng",
    ("Bangla", "Bengali"): "ben_Beng",
    ("Bodo", "Devanagari"): "brx_Deva",
    ("Dogri", "Devanagari"): "doi_Deva",
    ("Konkani", "Devanagari"): "gom_Deva",
    ("Gujarati", "Gujarati"): "guj_Gujr",
    ("Hindi", "Devanagari"): "hin_Deva",
    ("Kannada", "Kannada"): "kan_Knda",
    ("Kashmiri", "Perso-Arabic"): "kas_Arab",
    ("Kashmiri", "Devanagari"): "kas_Deva",
    ("Maithili", "Devanagari"): "mai_Deva",
    ("Malayalam", "Malayalam"): "mal_Mlym",
    ("Marathi", "Devanagari"): "mar_Deva",
    ("Manipuri", "Bengali"): "mni_Beng",
    ("Manipuri", "Meetei-Mayek"): "mni_Mtei",
    ("Nepali", "Devanagari"): "npi_Deva",
    ("Oriya", "Oriya"): "ory_Orya",
    ("Punjabi", "Gurmukhi"): "pan_Guru",
    ("Sanskrit", "Devanagari"): "san_Deva",
    ("Santali", "Ol-Chiki"): "sat_Olck",
    ("Sindhi", "Perso-Arabic"): "snd_Arab",
    ("Tamil", "Tamil"): "tam_Taml",
    ("Telugu", "Telugu"): "tel_Telu",
    ("Urdu", "Perso-Arabic"): "urd_Arab",
}
LABELS = list(PAIRS.values())
SEED = 42
MAX_TEST = 2048


def read_rows() -> list[dict[str, str]]:
    path = hf_hub_download(
        SOURCE, "bhasha-abhijnaanam.zip", repo_type="dataset", revision=REVISION
    )
    with zipfile.ZipFile(path) as archive:
        rows = json.loads(archive.read("bhasha-abhijnaanam.json"))["data"]
    # An unmatched name must fail here: v1 dropped five pairs without an error.
    found = {(row["language"], row["script"]) for row in rows}
    if found != PAIRS.keys():
        raise ValueError(f"Language-script pairs differ: {found ^ PAIRS.keys()}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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

    labels_of_text: dict[str, set[str]] = defaultdict(set)
    texts: dict[str, dict[str, None]] = {label: {} for label in LABELS}
    dropped: Counter[str] = Counter()
    rows = read_rows()
    for row in rows:
        text, label = (
            row["native sentence"].strip(),
            PAIRS[row["language"], row["script"]],
        )
        labels_of_text[text].add(label)
        if len(text) <= 3:
            dropped["3 characters or fewer"] += 1
        elif text in texts[label]:
            dropped["duplicate"] += 1
        else:
            texts[label][text] = None

    features = Features({"text": Value("string"), "label": ClassLabel(names=LABELS)})
    train, test = [], []
    for i, label in enumerate(LABELS):
        kept = [text for text in texts[label] if len(labels_of_text[text]) == 1]
        dropped["in more than one language"] += len(texts[label]) - len(kept)
        split = Dataset.from_dict(
            {"text": kept, "label": [i] * len(kept)}, features=features
        ).train_test_split(test_size=min(MAX_TEST, int(len(kept) * 0.7)), seed=SEED)
        train.append(split["train"])
        test.append(split["test"])
        print(f"{label}: {len(split['train'])} train, {len(split['test'])} test")
    dataset = DatasetDict(
        {"train": concatenate_datasets(train), "test": concatenate_datasets(test)}
    )
    print(f"{len(rows)} texts, dropped {dict(dropped)} -> {dataset.num_rows}")

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, ds in dataset.items():
            ds.to_parquet(args.output_dir / f"{name}.parquet")
    if args.push:
        dataset.push_to_hub(args.repo_id)


if __name__ == "__main__":
    main()
