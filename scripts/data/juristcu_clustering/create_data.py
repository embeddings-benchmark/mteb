"""Build MTEB-BR/juristcu-clustering from LeandroRibeiro/JurisTCU.

Documents are the ``EXCERTO`` field of the JurisTCU corpus (HTML tags removed,
entities unescaped, whitespace collapsed), labelled by TCU's own ``AREA``
taxonomy (10 areas). For each area we sample up to 500 documents with
``random_state=42`` and then drop the excerpts that the source could not
retrieve (the placeholder "Não foi possível obter o conteúdo.", 34 characters;
any text under 50 characters). That is why some areas end with 497-499 rows.

Running this script reproduces the published dataset row for row.

    python scripts/data/juristcu_clustering/create_data.py [--push-to-hub]
"""

from __future__ import annotations

import argparse
import html
import re

import pandas as pd
from huggingface_hub import hf_hub_download

SOURCE_REPO = "LeandroRibeiro/JurisTCU"
SOURCE_REVISION = "3315ff726bd0870cf857623a4c88860c9c60ec6a"
TARGET_REPO = "MTEB-BR/juristcu-clustering"
PUBLISHED_REVISION = "f933f2e7b8186ecafe65b79b246099e63d33eecb"
PER_AREA = 500
MIN_CHARS = 50
SEED = 42


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def build() -> pd.DataFrame:
    src = pd.read_csv(
        hf_hub_download(
            SOURCE_REPO, "doc.csv", repo_type="dataset", revision=SOURCE_REVISION
        )
    )
    src["sentences"] = src["EXCERTO"].map(clean)
    out = src.groupby("AREA", group_keys=False).apply(
        lambda g: g.sample(n=min(PER_AREA, len(g)), random_state=SEED)
    )
    out = out[out["sentences"].str.len() >= MIN_CHARS]
    return out.rename(columns={"AREA": "label"})[["sentences", "label"]].reset_index(
        drop=True
    )


def verify(df: pd.DataFrame) -> None:
    pub = pd.read_parquet(
        hf_hub_download(
            TARGET_REPO,
            "data/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=PUBLISHED_REVISION,
        )
    )
    same = df.values.tolist() == pub[["sentences", "label"]].values.tolist()
    print(f"rebuilt={len(df)} published={len(pub)} identical_incl_order={same}")
    assert same


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-to-hub", action="store_true")
    args = ap.parse_args()
    data = build()
    print(data.label.value_counts().to_string())
    verify(data)
    if args.push_to_hub:
        from datasets import Dataset

        Dataset.from_pandas(data, preserve_index=False).push_to_hub(
            TARGET_REPO, split="test"
        )
