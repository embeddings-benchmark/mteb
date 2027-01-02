"""Build the smaller versions of slow retrieval tasks from the full tasks.

    python scripts/data/smaller_retrieval_tasks/create_data.py NEW_TASK [--predictions DIR] [--push]

The hard negatives of EncyclopediaVQA and VisualNews need the predictions of the models in
`HARD_NEGATIVES` on the full task, saved with
`mteb.evaluate(model, task, prediction_folder=DIR)`.

Identical EncyclopediaVQA documents get the same score, so which copy a model ranks first can
differ between runs. The copies are merged, only the id that is kept can differ.
A rebuild of VisualNews has two captions more than the 82,001 published ones, because their
scores differ from the 11th caption only by rounding.

The SSW60 images are picked in `mteb/tasks/retrieval/eng/ssw60.py`, because the authors don't
allow redistributing them.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, Image, Video
from PIL import Image as PILImage

import mteb

FULL_TASK = {
    "EncyclopediaVQAIT2ITHardNegatives": "EncyclopediaVQAIT2ITRetrieval",
    "VisualNewsI2THardNegatives": "VisualNewsI2TRetrieval",
    "Shot2Story20KMiniV2ARetrieval": "Shot2Story20KV2ARetrieval",
    "FoleyBenchMiniVT2ARetrieval": "FoleyBenchVT2ARetrieval",
}
OMNI_MODELS = [
    "BidirLM/BidirLM-Omni-2.5B-Embedding",
    "EximiusLabs/fusion-embedding-2-2b-preview",
    "LCO-Embedding/LCO-Embedding-Omni-3B-2605",
    "encord-team/ebind-full",
    "google/embeddinggemma-2",
    "nvidia/omni-embed-nemotron-3b",
]
# new task: (queries, documents per query and model, models)
HARD_NEGATIVES = {
    "EncyclopediaVQAIT2ITHardNegatives": (
        1000,
        5,
        [*OMNI_MODELS, "Qwen/Qwen3-VL-Embedding-2B"],
    ),
    "VisualNewsI2THardNegatives": (
        1500,
        10,
        [
            *OMNI_MODELS,
            "google/siglip-so400m-patch14-384",
            "google/siglip2-so400m-patch14-384",
            "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
            "openai/clip-vit-large-patch14",
        ],
    ),
}
N_CLIPS = 1000
MIN_CAPTION_LENGTH = 10

Qrels = dict[str, dict[str, int]]


def sample(ids: list[str], n: int) -> list[str]:
    picked = np.random.default_rng(0).choice(len(ids), n, replace=False)
    return [ids[i] for i in sorted(picked)]


def most_similar_length(ids: list[str], seconds: list[float], n: int) -> list[str]:
    """The n clips with the smallest difference between the shortest and the longest."""
    order = np.argsort(seconds, kind="stable")
    ordered = np.asarray(seconds)[order]
    start = int(np.argmin(ordered[n - 1 :] - ordered[: len(ordered) - n + 1]))
    return [ids[i] for i in sorted(order[start : start + n])]


def top_documents(
    folder: Path, model: str, task: str, queries: list[str], n: int
) -> set[str]:
    path = next((folder / model.replace("/", "__")).glob(f"*/{task}_predictions.json"))
    scores = json.loads(path.read_text(encoding="utf-8"))["default"]["test"]
    return {
        doc_id
        for query_id in queries
        for doc_id in sorted(scores[query_id], key=scores[query_id].get, reverse=True)[
            :n
        ]
    }


def video_seconds(videos: Dataset) -> list[float]:
    from torchcodec.decoders import VideoDecoder

    videos = videos.select_columns("video").cast_column("video", Video(decode=False))
    return [
        VideoDecoder(
            row["video"]["bytes"] or row["video"]["path"]
        ).metadata.duration_seconds
        for row in videos
    ]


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


def merge_identical(corpus: Dataset, qrels: Qrels) -> tuple[Dataset, Qrels]:
    """Keep the first of the documents with the same text and image."""
    first: dict[tuple[str, str], str] = {}
    kept_id = {}
    for row in corpus.cast_column("image", Image(decode=False)):
        key = (row["text"], hashlib.md5(row["image"]["bytes"]).hexdigest())
        kept_id[row["id"]] = first.setdefault(key, row["id"])
    qrels = {
        query_id: {kept_id[doc_id]: score for doc_id, score in docs.items()}
        for query_id, docs in qrels.items()
    }
    return select(corpus, set(kept_id.values())), qrels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=FULL_TASK)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    full = mteb.get_task(FULL_TASK[args.task])
    full.load_data()
    data = full.dataset["default"]["test"]
    qrels = {
        query_id: {doc_id: score for doc_id, score in docs.items() if score > 0}
        for query_id, docs in data["relevant_docs"].items()
    }
    query_ids = [i for i in data["queries"]["id"] if qrels.get(i)]

    left_out: set[str] = set()
    if args.task == "VisualNewsI2THardNegatives":
        left_out = {
            doc_id
            for doc_id, text in zip(data["corpus"]["id"], data["corpus"]["text"])
            if len(text.strip()) < MIN_CAPTION_LENGTH
        }
        query_ids = [i for i in query_ids if not left_out & set(qrels[i])]

    negatives: set[str] = set()
    if args.task in HARD_NEGATIVES:
        n_queries, n_docs, models = HARD_NEGATIVES[args.task]
        picked = sample(query_ids, n_queries)
        for model in models:
            negatives |= top_documents(
                args.predictions, model, full.metadata.name, picked, n_docs
            )
    elif args.task == "Shot2Story20KMiniV2ARetrieval":
        picked = most_similar_length(query_ids, video_seconds(data["queries"]), N_CLIPS)
    else:
        picked = sample(query_ids, N_CLIPS)

    qrels = {query_id: qrels[query_id] for query_id in picked}
    relevant = {doc_id for docs in qrels.values() for doc_id in docs}
    queries = select(data["queries"], set(picked))
    corpus = select(data["corpus"], (relevant | negatives) - left_out)
    if args.task == "EncyclopediaVQAIT2ITHardNegatives":
        queries, corpus = to_rgb(queries), to_rgb(corpus)
        corpus, qrels = merge_identical(corpus, qrels)

    task = mteb.get_task(args.task)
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
        task.push_dataset_to_hub(task.metadata.dataset["path"])


if __name__ == "__main__":
    main()
