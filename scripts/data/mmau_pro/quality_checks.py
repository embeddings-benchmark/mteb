"""Quality checks for the MMAU-Pro reranking tasks that do not need the audio.

Checks answer leakage in the question text, how often question wordings repeat,
draws a fixed sample of questions for manual reading, and measures a text-only
shortcut (question text against the options, no audio) with a small text
embedding model.

Run from the repository root:

    python -m scripts.data.mmau_pro.quality_checks --log-dir <dir> \
        --task=MMAUProMiniAT2TReranking
    python -m scripts.data.mmau_pro.quality_checks --log-dir <dir> --text-model=none

`--text-model=none` skips the embedding model and runs only the static checks.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset

import mteb


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


_TREND_OPTIONS = {"increase", "decrease", "remain constant", "not enough information"}


def _trend_guess(question: str) -> str:
    """Answer a templated trend item from its question wording alone."""
    return "decrease" if "reversed" in question.casefold() else "increase"


def _contains(question: str, option: str) -> bool:
    option = _norm(option)
    # Very short options (digits, single letters) match by accident.
    if len(option) < 4:
        return False
    return re.search(rf"\b{re.escape(option)}\b", _norm(question)) is not None


def _wilson(successes: int, total: int) -> tuple[float, float]:
    z = 1.96
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = (
        z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / (1 + z * z / total)
    )
    return centre - half, centre + half


def main() -> None:
    """Run all checks and write per-row and summary logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument(
        "--task",
        choices=("MMAUProAT2TReranking", "MMAUProMiniAT2TReranking"),
        default="MMAUProAT2TReranking",
    )
    parser.add_argument("--text-model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    started = time.time()
    args.log_dir.mkdir(parents=True, exist_ok=True)

    dataset = mteb.get_task(args.task).metadata.dataset

    def _load(config: str, columns: list[str]) -> list[dict]:
        # Streaming reads only the requested columns, so no audio is downloaded.
        return list(
            load_dataset(
                dataset["path"],
                config,
                split="test",
                revision=dataset["revision"],
                columns=columns,
                streaming=True,
            )
        )

    queries = _load("queries", ["id", "text", "category"])
    corpus = {row["id"]: row["text"] for row in _load("corpus", ["id", "text"])}
    gold = {
        row["query-id"]: row["corpus-id"]
        for row in _load("qrels", ["query-id", "corpus-id", "score"])
    }
    candidates = {
        row["query-id"]: row["corpus-ids"]
        for row in _load("top_ranked", ["query-id", "corpus-ids"])
    }

    doc_ids = sorted(corpus)
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    use_model = args.text_model.lower() != "none"
    if use_model:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.text_model)
        is_e5 = "e5" in args.text_model
        question_vectors = model.encode(
            [("query: " if is_e5 else "") + query["text"] for query in queries],
            normalize_embeddings=True,
            batch_size=64,
        )
        doc_vectors = model.encode(
            [("passage: " if is_e5 else "") + corpus[doc_id] for doc_id in doc_ids],
            normalize_embeddings=True,
            batch_size=64,
        )
    else:
        # Constant vectors: the text-only columns are then not meaningful and
        # are left out of the summary.
        question_vectors = np.zeros((len(queries), 1))
        doc_vectors = np.zeros((len(doc_ids), 1))

    wording = Counter(_norm(query["text"]) for query in queries)
    prefix = Counter(" ".join(_norm(query["text"]).split()[:5]) for query in queries)
    answers_by_wording: dict[str, Counter[str]] = defaultdict(Counter)
    for query in queries:
        answers_by_wording[_norm(query["text"])][_norm(corpus[gold[query["id"]]])] += 1
    rows = []
    for query, vector in zip(queries, question_vectors, strict=True):
        ids = candidates[query["id"]]
        scores = doc_vectors[[doc_index[doc_id] for doc_id in ids]] @ vector
        predicted = ids[int(np.argmax(scores))]
        options = [corpus[doc_id] for doc_id in ids]
        longest = ids[int(np.argmax([len(option) for option in options]))]
        # Leave-one-out prior: the most common answer of other queries that use
        # exactly the same question wording, if it is one of this query's options.
        others = answers_by_wording[_norm(query["text"])].copy()
        others[_norm(corpus[gold[query["id"]]])] -= 1
        prior = [
            answer
            for answer, count in others.most_common()
            if count > 0 and answer in {_norm(option) for option in options}
        ]
        rows.append(
            {
                "id": query["id"],
                "category": query["category"],
                "question": query["text"],
                "answer": corpus[gold[query["id"]]],
                "options": json.dumps(options, ensure_ascii=False),
                "num_options": len(options),
                "trend_template": _TREND_OPTIONS <= {_norm(o) for o in options},
                "trend_wording_rule_correct": _trend_guess(query["text"])
                == _norm(corpus[gold[query["id"]]]),
                "question_contains_answer": _contains(
                    query["text"], corpus[gold[query["id"]]]
                ),
                "question_contains_distractor": any(
                    _contains(query["text"], corpus[doc_id])
                    for doc_id in ids
                    if doc_id != gold[query["id"]]
                ),
                "same_wording_count": wording[_norm(query["text"])],
                "same_five_word_prefix_count": prefix[
                    " ".join(_norm(query["text"]).split()[:5])
                ],
                "text_only_correct": predicted == gold[query["id"]],
                "longest_option_correct": longest == gold[query["id"]],
                "wording_prior_available": bool(prior),
                "wording_prior_correct": bool(prior)
                and prior[0] == _norm(corpus[gold[query["id"]]]),
            }
        )

    with (args.log_dir / "rows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sample = random.Random(args.seed).sample(rows, args.sample_size)
    with (args.log_dir / "question_sample.jsonl").open("w", encoding="utf-8") as file:
        for row in sample:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = len(rows)
    trend = [row for row in rows if row["trend_template"]]
    others = [row for row in rows if not row["trend_template"]]
    correct = sum(row["text_only_correct"] for row in rows)
    by_category: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row["text_only_correct"])
    num_options = Counter(len(ids) for ids in candidates.values())
    summary = {
        "dataset": dataset,
        "parameters": vars(args) | {"log_dir": str(args.log_dir)},
        "queries": total,
        "options_per_query": dict(num_options),
        "chance_accuracy": sum(count / n for n, count in num_options.items()) / total,
        "gold_position_in_candidate_list": dict(
            sorted(
                Counter(
                    candidates[query_id].index(doc_id)
                    for query_id, doc_id in gold.items()
                ).items()
            )
        ),
        "text_only": None
        if not use_model
        else {
            "model": args.text_model,
            "accuracy": correct / total,
            "wilson_95": _wilson(correct, total),
            "by_category": {
                category: {"n": len(values), "accuracy": sum(values) / len(values)}
                for category, values in sorted(by_category.items())
            },
        },
        "longest_option_accuracy": sum(r["longest_option_correct"] for r in rows)
        / total,
        "trend_template": {
            "queries": len(trend),
            "wording_rule_accuracy": sum(r["trend_wording_rule_correct"] for r in trend)
            / max(1, len(trend)),
            "chance_accuracy_without_them": sum(1 / r["num_options"] for r in others)
            / max(1, len(others)),
            "longest_option_accuracy_without_them": sum(
                r["longest_option_correct"] for r in others
            )
            / max(1, len(others)),
        },
        "same_wording_answer_prior": {
            "queries_with_prior": sum(r["wording_prior_available"] for r in rows),
            "accuracy_on_those": sum(r["wording_prior_correct"] for r in rows)
            / max(1, sum(r["wording_prior_available"] for r in rows)),
        },
        "question_contains_answer": sum(r["question_contains_answer"] for r in rows),
        "question_contains_distractor": sum(
            r["question_contains_distractor"] for r in rows
        ),
        "unique_question_wordings": len(wording),
        "queries_with_wording_used_3_or_more_times": sum(
            count for count in wording.values() if count >= 3
        ),
        "queries_with_five_word_prefix_used_10_or_more_times": sum(
            count for count in prefix.values() if count >= 10
        ),
        "top_wordings": wording.most_common(25),
        "top_five_word_prefixes": prefix.most_common(25),
        "seconds": round(time.time() - started, 1),
    }
    (args.log_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
