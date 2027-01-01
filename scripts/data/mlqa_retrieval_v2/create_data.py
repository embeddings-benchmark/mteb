"""Rebuilds the `ara-deu` qrels of MLQARetrieval.v2 from the original MLQA release.

The corrected files were uploaded by yoonLM in https://huggingface.co/datasets/mteb/MLQARetrieval/discussions/1.
This script does not upload anything. It checks that the rebuilt qrels are the same as the corrected ones.
"""

import io
import json
import urllib.request
import zipfile
from collections import defaultdict

import pandas as pd

MLQA_URL = "https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip"
HUB_URL = "https://huggingface.co/datasets/mteb/MLQARetrieval/resolve/{}/ara-deu-{}/{}-00000-of-00001.parquet"
V1_REVISION = "cf59ddd8f4aaf39ce1869361e09252698c340945"
V2_REVISION = "8c1ec53d7d8f5435d45bdecfa0454824c22ce187"


def load_pairs(revision: str, split: str) -> set[tuple[str, str]]:
    qrels = pd.read_parquet(HUB_URL.format(revision, "qrels", split))
    return set(zip(qrels["query-id"], qrels["corpus-id"]))


def rebuild_pairs(mlqa: zipfile.ZipFile, split: str) -> set[tuple[str, str]]:
    name = {"validation": "dev", "test": "test"}[split]
    data = json.loads(mlqa.read(f"MLQA_V1/{name}/{name}-context-ar-question-de.json"))
    contexts = defaultdict(set)  # German question -> Arabic passages
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                contexts[qa["question"]].add(paragraph["context"])

    queries = pd.read_parquet(HUB_URL.format(V1_REVISION, "queries", split))
    corpus = pd.read_parquet(HUB_URL.format(V1_REVISION, "corpus", split))
    corpus_ids = defaultdict(set)
    for corpus_id, text in zip(corpus["id"], corpus["text"]):
        corpus_ids[text].add(corpus_id)
    return {
        (query_id, corpus_id)
        for query_id, text in zip(queries["id"], queries["text"])
        for context in contexts[text]
        for corpus_id in corpus_ids[context]
    }


if __name__ == "__main__":
    with urllib.request.urlopen(MLQA_URL) as response:
        mlqa = zipfile.ZipFile(io.BytesIO(response.read()))
    for split in ("validation", "test"):
        rebuilt = rebuild_pairs(mlqa, split)
        correct_v1 = len(rebuilt & load_pairs(V1_REVISION, split))
        print(f"{split}: {len(rebuilt)} links, {correct_v1} of them in v1")
        assert rebuilt == load_pairs(V2_REVISION, split)
