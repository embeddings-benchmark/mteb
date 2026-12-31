"""Build MTEB-BR/MedPTClustering from AKCIT/MedPT.

Each MedPT question carries the ``medical_specialty`` of the professional who
answered it. When the professional lists several specialties the field holds a
comma-separated list (e.g. "Psicólogo, Psicanalista"), which overlaps with the
single-specialty labels. We therefore keep only rows whose ``medical_specialty``
is a single specialty (no comma), take the 12 most frequent ones and sample 50
questions from each with ``random_state=42`` (600 questions in total).

The first published revision (230d08b2) did not apply the single-specialty
filter, so "Psicólogo" and "Psicólogo, Psicanalista" were two separate clusters.
With the filter, the 11 shared specialties keep exactly the same 50 questions
each and "Psicólogo, Psicanalista" is replaced by "Nutricionista".
Pass ``--legacy`` to rebuild the old revision instead.

    python scripts/data/medpt_clustering/create_data.py [--legacy] [--push-to-hub]
"""

from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd
from huggingface_hub import hf_hub_download

SOURCE_REPO = "AKCIT/MedPT"
SOURCE_REVISION = "6a55a33e289539ad676da89dd20208729acc7509"
SOURCE_FILE = "data/train-00000-of-00001.parquet"
TARGET_REPO = "MTEB-BR/MedPTClustering"
LEGACY_REVISION = "230d08b2cdf8fe8447fc65b2aa8aa6b13b1776dc"
TOP_K = 12
PER_SPECIALTY = 50
SEED = 42


def build(legacy: bool = False) -> pd.DataFrame:
    path = hf_hub_download(
        SOURCE_REPO, SOURCE_FILE, repo_type="dataset", revision=SOURCE_REVISION
    )
    df = pd.read_parquet(path, columns=["question", "medical_specialty"])
    df = df.dropna(subset=["question", "medical_specialty"]).reset_index(drop=True)
    if not legacy:
        df = df[~df["medical_specialty"].str.contains(",", regex=False)]

    top = df["medical_specialty"].value_counts().head(TOP_K).index.tolist()
    rows = []
    for spec, group in df[df["medical_specialty"].isin(top)].groupby(
        "medical_specialty"
    ):
        for q in group.sample(n=min(PER_SPECIALTY, len(group)), random_state=SEED)[
            "question"
        ]:
            q = str(q).strip()
            if q:
                rows.append({"sentences": q, "label": str(spec)})
    return pd.DataFrame(rows)


def compare_with_legacy(new: pd.DataFrame) -> None:
    old = pd.read_parquet(
        hf_hub_download(
            TARGET_REPO,
            "data/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=LEGACY_REVISION,
        )
    )
    a, b = (
        Counter(zip(new.sentences, new.label)),
        Counter(zip(old.sentences, old.label)),
    )
    print(
        f"rows={len(new)} labels={new.label.nunique()} shared_with_{LEGACY_REVISION[:8]}={sum((a & b).values())}"
    )
    print(
        "removed labels:",
        sorted(set(old.label) - set(new.label)),
        "added labels:",
        sorted(set(new.label) - set(old.label)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--legacy",
        action="store_true",
        help="rebuild the first published revision (no single-specialty filter)",
    )
    ap.add_argument("--push-to-hub", action="store_true")
    args = ap.parse_args()
    data = build(legacy=args.legacy)
    print(data.label.value_counts().to_string())
    compare_with_legacy(data)
    if args.push_to_hub:
        from datasets import Dataset

        Dataset.from_pandas(data, preserve_index=False).push_to_hub(
            TARGET_REPO, split="test"
        )
