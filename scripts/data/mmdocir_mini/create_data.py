"""Build MMDocIRMiniT2ITRetrieval from random whole documents of MMDocIRT2ITRetrieval.

    python scripts/data/mmdocir_mini/create_data.py [--push]

Documents are added in random order while a domain stays within 600 pages. A domain that then
has under 40 questions gets more documents of up to 200 pages, until it has 40.
"""

from __future__ import annotations

import argparse

import numpy as np

import mteb

MAX_PAGES = 600
MIN_QUESTIONS = 40
MAX_PAGES_EXTRA_DOCUMENT = 200


def pick_documents(
    document_of: dict[str, tuple[int, ...]], rng: np.random.Generator
) -> set[tuple[int, ...]]:
    """Pick documents, given the page numbers of the document each question is about."""
    documents = sorted(set(document_of.values()))
    picked: set[tuple[int, ...]] = set()
    n_pages = 0
    for i in rng.permutation(len(documents)):
        document = documents[i]
        if picked and n_pages + len(document) > MAX_PAGES:
            n_questions = sum(d in picked for d in document_of.values())
            if n_questions >= MIN_QUESTIONS or len(document) > MAX_PAGES_EXTRA_DOCUMENT:
                continue
        picked.add(document)
        n_pages += len(document)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    full = mteb.get_task("MMDocIRT2ITRetrieval")
    full.load_data()
    task = mteb.get_task("MMDocIRMiniT2ITRetrieval")
    task.dataset = {}
    split = full.metadata.eval_splits[0]
    rng = np.random.default_rng(0)
    for domain, splits in full.dataset.items():
        data = splits[split]
        page_number = {page: i for i, page in enumerate(data["corpus"]["id"])}
        # every question is ranked against the pages of its own document
        document_of = {
            question: tuple(
                sorted(page_number[p] for p in data["top_ranked"][question])
            )
            for question in data["queries"]["id"]
        }
        picked = pick_documents(document_of, rng)
        questions = [q for q, document in document_of.items() if document in picked]
        rows = [i for i, q in enumerate(document_of) if document_of[q] in picked]
        pages = sorted(i for document in picked for i in document)
        task.dataset[domain] = {
            split: {
                "queries": data["queries"].select(rows),
                "corpus": data["corpus"].select(pages),
                "relevant_docs": {q: data["relevant_docs"][q] for q in questions},
                "top_ranked": {q: data["top_ranked"][q] for q in questions},
            }
        }
        print(domain, len(questions), "questions", len(pages), "pages")
    task.data_loaded = True
    if args.push:
        task.push_dataset_to_hub(task.metadata.dataset["path"])


if __name__ == "__main__":
    main()
