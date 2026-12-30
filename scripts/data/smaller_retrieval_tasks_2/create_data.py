"""Build the smaller versions of slow retrieval tasks from the full tasks.

    python scripts/data/smaller_retrieval_tasks_2/create_data.py NEW_TASK [--predictions DIR] [--push]

The tasks with hard negatives need the predictions of the models in `HARD_NEGATIVES` on the
full task, saved with `mteb.evaluate(model, task, prediction_folder=DIR)`.
Documents with exactly the same score can be picked in another order: a rebuild of CovidRetrieval
differs from the published corpus in 4 of 11,055 articles.

WikiVideoCaptionMini also has an `attribution.csv` on the Hub with the rows of the full
dataset for the photos and videos that are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import Dataset, Image, Video, concatenate_datasets
from PIL import Image as PILImage

import mteb

FULL_TASK = {
    "CommonVoiceMicro21T2ARetrieval": "CommonVoiceMini21T2ARetrieval",
    "YouCook2MiniT2VARetrieval": "YouCook2T2VARetrieval",
    "ActivityNetCaptionsMiniT2VRetrieval": "ActivityNetCaptionsT2VRetrieval",
    "WikiVideoCaptionMiniIT2VRetrieval": "WikiVideoCaptionIT2VRetrieval",
    "CIRRIT2IHardNegatives": "CIRRIT2IRetrieval",
    "CoVRRVT2VHardNegatives": "CoVRRVT2VRetrieval",
    "TRECCOVIDHardNegatives": "TRECCOVID",
    "CovidRetrievalHardNegatives": "CovidRetrieval",
}
N_QUERIES = {
    "ActivityNetCaptionsMiniT2VRetrieval": 1500,
    "WikiVideoCaptionMiniIT2VRetrieval": 1000,
    "YouCook2MiniT2VARetrieval": 1000,
    "CIRRIT2IHardNegatives": 1000,
    "CoVRRVT2VHardNegatives": 500,
}
N_PER_LOCALE = 50
MIN_ARTICLE_LENGTH = 10

BIDIRLM = "BidirLM/BidirLM-Omni-2.5B-Embedding"
FUSION = "EximiusLabs/fusion-embedding-2-2b-preview"
LCO = "LCO-Embedding/LCO-Embedding-Omni-3B-2605"
EBIND = "encord-team/ebind-full"
GEMMA = "google/embeddinggemma-2"
JINA = "jinaai/jina-embeddings-v5-omni-nano"
NEMOTRON = "nvidia/omni-embed-nemotron-3b"
TEXT_MODELS = [
    "BAAI/bge-m3",
    "intfloat/multilingual-e5-base",
    "sentence-transformers/all-MiniLM-L6-v2",
]
OMNI_MODELS = [BIDIRLM, FUSION, LCO, EBIND, GEMMA, JINA, NEMOTRON]
# new task: (documents per query and model, models)
HARD_NEGATIVES = {
    "CIRRIT2IHardNegatives": (
        5,
        [
            *OMNI_MODELS,
            "Qwen/Qwen3-VL-Embedding-2B",
            "google/siglip-so400m-patch14-384",
            "openai/clip-vit-large-patch14",
        ],
    ),
    "CoVRRVT2VHardNegatives": (3, OMNI_MODELS),
    "TRECCOVIDHardNegatives": (50, [BIDIRLM, LCO, EBIND, GEMMA, JINA, *TEXT_MODELS]),
    "CovidRetrievalHardNegatives": (10, [*OMNI_MODELS, *TEXT_MODELS]),
}


def ranked_documents(
    folder: Path, model: str, task: str, split: str
) -> dict[str, list[str]]:
    path = next((folder / model.replace("/", "__")).glob(f"*/{task}_predictions.json"))
    predictions = json.loads(path.read_text(encoding="utf-8"))["default"][split]
    return {
        query_id: sorted(scores, key=scores.get, reverse=True)
        for query_id, scores in predictions.items()
    }


def media_hashes(ds: Dataset, column: str) -> dict[str, str]:
    feature = Image(decode=False) if column == "image" else Video(decode=False)
    media = ds.select_columns(["id", column]).cast_column(column, feature)
    return {
        row["id"]: hashlib.sha256(
            row[column]["bytes"] or Path(row[column]["path"]).read_bytes()
        ).hexdigest()
        for row in media
    }


def select(ds: Dataset, ids: set[str]) -> Dataset:
    return ds.select([i for i, x in enumerate(ds["id"]) if x in ids])


def to_rgb(ds: Dataset) -> Dataset:
    def convert(row: dict) -> dict:
        image = PILImage.open(io.BytesIO(row["image"]["bytes"]))
        if image.mode != "RGB":
            out = io.BytesIO()
            image.convert("RGB").save(out, "PNG")
            row["image"] = {"bytes": out.getvalue(), "path": None}
        return row

    return (
        ds.cast_column("image", Image(decode=False))
        .map(convert)
        .cast_column("image", Image())
    )


def common_voice(full: mteb.AbsTask, push_to: str | None) -> Dataset:
    """50 clips per locale. Transcriptions that repeat within a locale are left out."""
    rng = np.random.default_rng(0)
    parts = []
    for locale, splits in full.dataset.items():
        data = splits["test"]
        texts = [" ".join(text.lower().split()) for text in data["queries"]["text"]]
        count = Counter(texts)
        usable = [i for i, t in enumerate(texts) if count[t] == 1 and len(t) > 3]
        rows = np.sort(rng.choice(usable, N_PER_LOCALE, replace=False))
        part = data["corpus"].select(rows)
        part = part.add_column("text", data["queries"].select(rows)["text"])
        parts.append(part.add_column("language", [locale] * len(part)))
    dataset = concatenate_datasets(parts)
    if push_to:
        dataset.push_to_hub(push_to, split="test")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=FULL_TASK)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    task = mteb.get_task(args.task)
    repo = task.metadata.dataset["path"]
    full = mteb.get_task(FULL_TASK[args.task])
    full.load_data()
    if args.task == "CommonVoiceMicro21T2ARetrieval":
        print(common_voice(full, repo if args.push else None))
        return

    split = full.metadata.eval_splits[0]
    data = full.dataset["default"][split]
    qrels = {
        query_id: {doc_id: score for doc_id, score in docs.items() if score > 0}
        for query_id, docs in data["relevant_docs"].items()
    }
    query_ids = [i for i in data["queries"]["id"] if qrels.get(i)]
    doc_ids = data["corpus"]["id"]
    rng = np.random.default_rng(0)

    own: dict[str, str] = {}  # the query's own image or video in the corpus
    left_out: set[str] = set()
    if args.task in {"CIRRIT2IHardNegatives", "CoVRRVT2VHardNegatives"}:
        column = "image" if args.task.startswith("CIRR") else "video"
        corpus_hash = media_hashes(data["corpus"], column)
        query_hash = media_hashes(data["queries"], column)
        count = Counter(corpus_hash.values())
        first: dict[str, str] = {}
        for doc_id in doc_ids:
            first.setdefault(corpus_hash[doc_id], doc_id)
        # repeated media are kept once, and queries with an ambiguous answer are left out
        left_out = {i for i in doc_ids if first[corpus_hash[i]] != i}
        usable = [
            i
            for i in query_ids
            if count[query_hash[i]] == 1
            and first[query_hash[i]] not in qrels[i]
            and all(count[corpus_hash[doc_id]] == 1 for doc_id in qrels[i])
        ]
        for i in rng.permutation(len(usable)):
            doc_id = first[query_hash[usable[i]]]
            if len(own) < N_QUERIES[args.task] and doc_id not in own.values():
                own[usable[i]] = doc_id
        picked = set(own)
    elif args.task == "YouCook2MiniT2VARetrieval":
        picked = set(rng.permutation(sorted(query_ids))[: N_QUERIES[args.task]])
    elif args.task in N_QUERIES:
        rows = rng.choice(len(query_ids), N_QUERIES[args.task], replace=False)
        picked = {query_ids[i] for i in rows}
    else:
        picked = set(query_ids)

    if args.task == "CovidRetrievalHardNegatives":
        texts = data["corpus"]["text"]
        left_out = {
            doc_id
            for doc_id, text in zip(doc_ids, texts)
            if len(text.strip()) < MIN_ARTICLE_LENGTH
        }

    negatives: set[str] = set()
    n_docs, models = HARD_NEGATIVES.get(args.task, (0, []))
    for model in models:
        ranked = ranked_documents(args.predictions, model, full.metadata.name, split)
        for query_id in picked:
            # short articles are removed after the top documents are taken
            skip = {own[query_id], *left_out} if own else set()
            top = [doc_id for doc_id in ranked[query_id] if doc_id not in skip]
            negatives |= set(top[:n_docs])

    relevant = {doc_id for query_id in picked for doc_id in qrels[query_id]}
    queries = select(data["queries"], picked)
    corpus = select(data["corpus"], relevant | (negatives - left_out))
    qrels = {own.get(query_id, query_id): qrels[query_id] for query_id in picked}
    if own:  # the query gets the id of its own image or video, which is then ignored
        ids = [own[i] for i in queries["id"]]
        queries = queries.remove_columns("id").add_column("id", ids)
    if args.task == "WikiVideoCaptionMiniIT2VRetrieval":
        queries = to_rgb(queries)

    task.dataset = {
        "default": {
            "test": {
                "queries": queries,
                "corpus": corpus,
                "relevant_docs": qrels,
                "top_ranked": None,
            }
        }
    }
    task.data_loaded = True
    print(args.task, len(queries), "queries", len(corpus), "documents")
    if args.push:
        task.push_dataset_to_hub(repo)


if __name__ == "__main__":
    main()
