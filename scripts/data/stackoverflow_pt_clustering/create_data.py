"""Build MTEB-BR/stackoverflow-clustering from pt.stackoverflow.com.

Selection rule (Stack Exchange API, ``/questions?sort=votes&order=desc``):
for each tag in ``TAGS`` (in this order) fetch the 200 highest-voted questions,
skip questions already taken by an earlier tag, and keep the first 150. Only
"css" runs out (128 left after removing questions already taken by "html" and
the other tags). Documents are the question titles (HTML entities unescaped),
labelled by the tag.

Vote counts change over time, so re-running the rule gives the same set of
questions today (checked in December 2026) but not always the same order.
``selection_manifest.jsonl`` records the question ids, labels and a SHA-256
prefix of each title in the published order. By default the script refetches
those ids and checks the titles against the published dataset; ``--from-votes``
re-runs the selection rule instead.

    python scripts/data/stackoverflow_pt_clustering/create_data.py [--from-votes] [--push-to-hub]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

API = "https://api.stackexchange.com/2.3"
SITE = "pt.stackoverflow"
TAGS = [
    "python",
    "java",
    "php",
    "javascript",
    "android",
    "mysql",
    "c#",
    "html",
    "css",
    "c",
]
PER_TAG, FETCH_PER_TAG = 150, 200
TARGET_REPO = "MTEB-BR/stackoverflow-clustering"
PUBLISHED_REVISION = "baea103af775d126bedd7e51e350c6e193557d0e"
MANIFEST = Path(__file__).with_name("selection_manifest.jsonl")


def _get(path: str, **params) -> dict:
    url = f"{API}/{path}?" + urllib.parse.urlencode({"site": SITE, **params})
    raw = urllib.request.urlopen(url, timeout=60).read()
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    time.sleep(0.5)
    return json.loads(raw)


def from_votes() -> pd.DataFrame:
    seen, rows = set(), []
    for tag in TAGS:
        items = []
        for page in (1, 2):
            items += _get(
                "questions",
                page=page,
                pagesize=FETCH_PER_TAG // 2,
                order="desc",
                sort="votes",
                tagged=tag,
            )["items"]
        kept = 0
        for it in items:
            if it["question_id"] in seen or kept >= PER_TAG:
                continue
            seen.add(it["question_id"])
            rows.append({"sentences": html.unescape(it["title"]), "label": tag})
            kept += 1
    return pd.DataFrame(rows)


def from_manifest() -> pd.DataFrame:
    manifest = [json.loads(line) for line in MANIFEST.open(encoding="utf-8")]
    titles: dict[int, str] = {}
    ids = [m["question_id"] for m in manifest]
    for i in range(0, len(ids), 100):
        chunk = ";".join(map(str, ids[i : i + 100]))
        for it in _get(f"questions/{chunk}", pagesize=100)["items"]:
            titles[it["question_id"]] = html.unescape(it["title"])
    changed = [
        m["question_id"]
        for m in manifest
        if hashlib.sha256(titles.get(m["question_id"], "").encode()).hexdigest()[:16]
        != m["title_sha256_16"]
    ]
    print(
        f"{len(manifest) - len(changed)}/{len(manifest)} titles unchanged since publication; changed/deleted: {changed}"
    )
    return pd.DataFrame(
        [
            {"sentences": titles.get(m["question_id"], ""), "label": m["label"]}
            for m in manifest
        ]
    )


def compare(df: pd.DataFrame) -> None:
    pub = pd.read_parquet(
        hf_hub_download(
            TARGET_REPO,
            "data/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=PUBLISHED_REVISION,
        )
    )
    same_order = df.values.tolist() == pub[["sentences", "label"]].values.tolist()
    same_set = sorted(map(tuple, df.values.tolist())) == sorted(
        map(tuple, pub[["sentences", "label"]].values.tolist())
    )
    print(
        f"rebuilt={len(df)} published={len(pub)} same_rows={same_set} same_order={same_order}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-votes", action="store_true")
    ap.add_argument("--push-to-hub", action="store_true")
    args = ap.parse_args()
    data = from_votes() if args.from_votes else from_manifest()
    compare(data)
    if args.push_to_hub:
        from datasets import Dataset

        Dataset.from_pandas(data, preserve_index=False).push_to_hub(
            TARGET_REPO, split="test"
        )
