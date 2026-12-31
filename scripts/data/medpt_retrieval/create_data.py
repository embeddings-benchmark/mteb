"""Build MTEB-BR/MedPTRetrieval from AKCIT/MedPT.

Selection: 500 question/answer pairs, stratified over the 7 ``question_type``
values (71 per type with ``random_state=42``, then topped up to 500 from the
remaining rows with the same seed). Each question is a query and its answer is
the single relevant document. Ids are ``q_``/``a_`` + the first 12 hex digits of
``sha1(question + "|||" + answer)``.

Running this script reproduces the published dataset (pinned revision below)
row for row. Pass ``--push-to-hub`` to upload a new revision.

    python scripts/data/medpt_retrieval/create_data.py [--push-to-hub]
"""

from __future__ import annotations

import argparse
import hashlib

import pandas as pd
from huggingface_hub import hf_hub_download

SOURCE_REPO = "AKCIT/MedPT"
SOURCE_REVISION = "6a55a33e289539ad676da89dd20208729acc7509"
SOURCE_FILE = "data/train-00000-of-00001.parquet"
TARGET_REPO = "MTEB-BR/MedPTRetrieval"
PUBLISHED_REVISION = "d54b959c65dd4af380386bf91c9ad05753add8e6"
SAMPLE_N = 500
SEED = 42


def build() -> dict[str, pd.DataFrame]:
    path = hf_hub_download(
        SOURCE_REPO, SOURCE_FILE, repo_type="dataset", revision=SOURCE_REVISION
    )
    df = pd.read_parquet(path, columns=["id", "question", "answer", "question_type"])

    n_per_type = SAMPLE_N // df["question_type"].nunique()
    sampled = df.groupby("question_type", group_keys=False).apply(
        lambda g: g.sample(n=min(n_per_type, len(g)), random_state=SEED)
    )
    if len(sampled) < SAMPLE_N:
        extras = df.drop(sampled.index).sample(
            n=SAMPLE_N - len(sampled), random_state=SEED
        )
        sampled = pd.concat([sampled, extras])
    sampled = sampled.head(SAMPLE_N).reset_index(drop=True)

    corpus, queries, qrels = [], [], []
    for row in sampled.itertuples():
        q, a = str(row.question).strip(), str(row.answer).strip()
        if not q or not a:
            continue
        h = hashlib.sha1(f"{q}|||{a}".encode()).hexdigest()[:12]
        queries.append({"id": f"q_{h}", "text": q})
        corpus.append({"id": f"a_{h}", "text": a, "title": ""})
        qrels.append({"query-id": f"q_{h}", "corpus-id": f"a_{h}", "score": 1})
    return {
        "corpus": pd.DataFrame(corpus).drop_duplicates("id").reset_index(drop=True),
        "queries": pd.DataFrame(queries).drop_duplicates("id").reset_index(drop=True),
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
        same = sorted(map(tuple, df[key].astype(str).values)) == sorted(
            map(tuple, pub[key].astype(str).values)
        )
        print(f"{name}: rebuilt={len(df)} published={len(pub)} identical={same}")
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
