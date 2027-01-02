"""Build MMDocIRMiniT2ITRetrieval with hard negatives from MMDocIRT2ITRetrieval.

    python scripts/data/mmdocir_mini/create_data.py --predictions DIR [--push]

Random documents are picked until a domain has 80 questions, with all their questions. Of these documents only
the relevant pages and the 15 pages that each model ranks highest for a question are kept.
This needs the predictions of the models on the full task, saved with
`mteb.evaluate(model, task, prediction_folder=DIR)`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import mteb

MIN_QUESTIONS = 80
PAGES_PER_MODEL = 15
MODELS = [
    "BidirLM/BidirLM-Omni-2.5B-Embedding",
    "EximiusLabs/fusion-embedding-2-2b-preview",
    "LCO-Embedding/LCO-Embedding-Omni-3B-2605",
    "Qwen/Qwen3-VL-Embedding-2B",
    "encord-team/ebind-full",
    "google/embeddinggemma-2",
    "nvidia/omni-embed-nemotron-3b",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    full = mteb.get_task("MMDocIRT2ITRetrieval")
    full.load_data()
    split = full.metadata.eval_splits[0]
    predictions = []
    for model in MODELS:
        folder = args.predictions / model.replace("/", "__")
        path = next(folder.glob(f"*/{full.metadata.name}_predictions.json"))
        predictions.append(json.loads(path.read_text(encoding="utf-8")))

    task = mteb.get_task("MMDocIRMiniT2ITRetrieval")
    task.dataset = {}
    rng = np.random.default_rng(0)
    for domain, splits in full.dataset.items():
        data = splits[split]
        page_number = {page: i for i, page in enumerate(data["corpus"]["id"])}
        # every question is ranked against the pages of its own document
        questions_of: dict[tuple[int, ...], list[str]] = {}
        for question in data["queries"]["id"]:
            pages = tuple(sorted(page_number[p] for p in data["top_ranked"][question]))
            questions_of.setdefault(pages, []).append(question)

        documents = sorted(questions_of)
        top_ranked: dict[str, list[str]] = {}
        for i in rng.permutation(len(documents)):
            if len(top_ranked) >= MIN_QUESTIONS:
                break
            questions = questions_of[documents[i]]
            kept = {page for q in questions for page in data["relevant_docs"][q]}
            for scores in predictions:
                for q in questions:
                    ranked = scores[domain][split][q]
                    ranked = sorted(ranked, key=ranked.get, reverse=True)
                    kept.update(ranked[:PAGES_PER_MODEL])
            pages = sorted(kept, key=page_number.get)
            top_ranked.update(dict.fromkeys(questions, pages))

        pages = sorted({page_number[p] for kept in top_ranked.values() for p in kept})
        rows = [i for i, q in enumerate(data["queries"]["id"]) if q in top_ranked]
        queries = data["queries"].select(rows)
        task.dataset[domain] = {
            split: {
                "queries": queries,
                "corpus": data["corpus"].select(pages),
                "relevant_docs": {q: data["relevant_docs"][q] for q in queries["id"]},
                "top_ranked": {q: top_ranked[q] for q in queries["id"]},
            }
        }
        print(domain, len(queries), "questions", len(pages), "pages")
    task.data_loaded = True
    if args.push:
        task.push_dataset_to_hub(task.metadata.dataset["path"])


if __name__ == "__main__":
    main()
