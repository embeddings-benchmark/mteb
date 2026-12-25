"""Build MTEB-BR/Quati from unicamp-dl/quati (1M-passage version).

Quati ships 50 test topics with 1,933 relevance judgements over a 1M-passage
ClueWeb22-PT pool. To keep the task tractable the corpus is subsampled in two
steps, both keeping every judged passage (any passage that appears in the
qrels, whatever its grade) and filling the rest with a seeded random draw of
the unjudged passages:

1. 1M -> 250k: judged passages in file order, then the unjudged passages
   (file order) shuffled with ``random.Random(42)``, truncated to 250k in total.
2. 250k -> 50k: the same rule applied to the 250k pool (judged passages first,
   unjudged ones shuffled with a fresh ``random.Random(42)``).

Queries and qrels are carried over unchanged. Running this script reproduces
the published corpus id-for-id and in the same order.

    python scripts/data/quati/create_data.py [--push-to-hub]
"""

from __future__ import annotations

import argparse
import random

import pandas as pd
from huggingface_hub import hf_hub_download

SOURCE_REPO = "unicamp-dl/quati"
SOURCE_REVISION = "e5279055bba3e7ba1bece5c0eddd0ba232df49c3"
TARGET_REPO = "MTEB-BR/Quati"
PUBLISHED_REVISION = "396da597371d9e9490af0191f46b472693f576d2"
SEED = 42
STEPS = (250_000, 50_000)


def _src(name: str) -> str:
    return hf_hub_download(
        SOURCE_REPO, name, repo_type="dataset", revision=SOURCE_REVISION
    )


def subsample(ids: list[str], judged: set[str], target: int) -> list[str]:
    gold = [i for i in ids if i in judged]
    rest = [i for i in ids if i not in judged]
    random.Random(SEED).shuffle(rest)
    return gold + rest[: max(0, target - len(gold))]


def build() -> dict[str, pd.DataFrame]:
    corpus: dict[str, str] = {}
    with open(_src("quati_1M.tsv"), encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                corpus[parts[0]] = parts[1]

    queries = []
    with open(_src("topics/quati_test_topics.tsv"), encoding="utf-8") as f:
        f.readline()  # header
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                queries.append({"id": parts[0], "text": parts[1]})

    qrels = []
    with open(_src("qrels/quati_1M_qrels.txt"), encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                qrels.append({"query-id": p[0], "corpus-id": p[2], "score": int(p[3])})

    judged = {r["corpus-id"] for r in qrels}
    ids = list(corpus)
    for target in STEPS:
        ids = subsample(ids, judged, target)
        print(f"pool -> {len(ids)} passages ({len(judged & set(ids))} judged)")
    return {
        "corpus": pd.DataFrame(
            {"id": ids, "text": [corpus[i] for i in ids], "title": [""] * len(ids)}
        ),
        "queries": pd.DataFrame(queries),
        "qrels": pd.DataFrame(qrels),
    }


def verify(data: dict[str, pd.DataFrame]) -> None:
    for name, df in data.items():
        pub = pd.read_parquet(
            hf_hub_download(
                TARGET_REPO,
                f"{name}/test-00000-of-00001.parquet",
                repo_type="dataset",
                revision=PUBLISHED_REVISION,
            )
        )
        key = list(pub.columns)
        same = (
            df[key].astype(str).values.tolist() == pub[key].astype(str).values.tolist()
        )
        print(
            f"{name}: rebuilt={len(df)} published={len(pub)} identical_incl_order={same}"
        )
        assert same, f"{name} differs from {TARGET_REPO}@{PUBLISHED_REVISION}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-to-hub", action="store_true")
    args = ap.parse_args()
    data = build()
    verify(data)
    if args.push_to_hub:
        from datasets import Dataset

        for name, df in data.items():
            Dataset.from_pandas(df, preserve_index=False).push_to_hub(
                TARGET_REPO, name, split="test"
            )
