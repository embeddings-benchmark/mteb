"""Build MTEB-BR/scielo-clustering from eduagarcia/scielo_abstracts.

Pool: Portuguese abstracts (``abstract_pt``) of articles with
``domain == "scielo.br"``, ``lang == "pt"`` and a pure CC-BY-4.0 ``license``.
Each article's Web of Science ``first_category`` was mapped to one of 8 broad
research areas and up to 500 abstracts per area were sampled.

The full category -> area table used at build time was not kept, so the
sampling step cannot be re-run from the rule alone. ``selection_manifest.jsonl``
(next to this script) records the selected ``scielo_id`` and area for every row,
in the published order. This script rebuilds the dataset from the pinned source
revision using that manifest and checks it is identical to the published one.
The categories that appear in the selection map to areas as in
``OBSERVED_CATEGORY_TO_AREA`` below.

    python scripts/data/scielo_clustering/create_data.py [--push-to-hub]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SOURCE_REPO = "eduagarcia/scielo_abstracts"
SOURCE_REVISION = "27270a55ee179365f2c77a80ba92557bd2b02264"
TARGET_REPO = "MTEB-BR/scielo-clustering"
PUBLISHED_REVISION = "c84cafc4789b384b8cdd1d6bc2c22966e7e36f03"
CC_BY_4 = "This work is licensed under a Creative Commons Attribution 4.0 International License."
MANIFEST = Path(__file__).with_name("selection_manifest.jsonl")

OBSERVED_CATEGORY_TO_AREA = {
    "AGRICULTURAL ENGINEERING": "Agricultural Sciences",
    "AGRICULTURE, DAIRY & ANIMAL SCIENCE": "Agricultural Sciences",
    "AGRICULTURE, MULTIDISCIPLINARY": "Agricultural Sciences",
    "AGRONOMY": "Agricultural Sciences",
    "ARCHITECTURE": "Engineering & Technology",
    "ART": "Humanities & Arts",
    "COMPUTER SCIENCE, INFORMATION SYSTEMS": "Mathematics & Computer Science",
    "ECOLOGY": "Biological/Life Sciences",
    "HUMANITIES, MULTIDISCIPLINARY": "Humanities & Arts",
    "INFORMATION SCIENCE & LIBRARY SCIENCE": "Mathematics & Computer Science",
    "MUSIC": "Humanities & Arts",
    "NURSING": "Health Sciences",
    "PHYSIOLOGY": "Biological/Life Sciences",
    "PLANT SCIENCES": "Biological/Life Sciences",
    "PSYCHOLOGY, PSYCHOANALYSIS": "Social Sciences",
    "PUBLIC, ENVIRONMENTAL & OCCUPATIONAL HEALTH": "Health Sciences",
    "REHABILITATION": "Health Sciences",
    "WATER RESOURCES": "Physical Sciences & Chemistry",
}


def load_pool() -> pd.DataFrame:
    files = sorted(
        f
        for f in HfApi().list_repo_files(
            SOURCE_REPO, repo_type="dataset", revision=SOURCE_REVISION
        )
        if f.endswith(".parquet")
    )
    cols = ["scielo_id", "domain", "lang", "license", "first_category", "abstract_pt"]
    src = pd.concat(
        [
            pq.read_table(
                hf_hub_download(
                    SOURCE_REPO, f, repo_type="dataset", revision=SOURCE_REVISION
                ),
                columns=cols,
            ).to_pandas()
            for f in files
        ],
        ignore_index=True,
    )
    pool = src[
        (src.domain == "scielo.br") & (src.lang == "pt") & (src.license == CC_BY_4)
    ]
    return pool.drop_duplicates("scielo_id").set_index("scielo_id")


def build() -> pd.DataFrame:
    pool = load_pool()
    manifest = [json.loads(line) for line in MANIFEST.open(encoding="utf-8")]
    rows = []
    for m in manifest:
        r = pool.loc[m["scielo_id"]]
        assert OBSERVED_CATEGORY_TO_AREA[r.first_category] == m["label"], m
        rows.append({"sentences": str(r.abstract_pt).strip(), "label": m["label"]})
    return pd.DataFrame(rows)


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
    verify(data)
    if args.push_to_hub:
        from datasets import Dataset

        Dataset.from_pandas(data, preserve_index=False).push_to_hub(
            TARGET_REPO, split="test"
        )
