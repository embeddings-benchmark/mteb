#!/usr/bin/env python3
"""Score MMARAT2TReranking with a model and with controls that expose shortcuts.

Three controls share the same questions, candidates, and qrels:

- `matched`: the query is the audio clip and the question (the real task).
- `question-only`: the audio column is removed, so only the question is encoded.
  A score far above chance means the options can be guessed without listening.
- `shuffled-audio`: every question is paired with the clip of another question.

Without `--model` only the model free checks run (chance rate, answer strings
contained in the question, option length heuristics).

    uv run --no-sync python scripts/data/mmar/evaluate.py
    uv run --no-sync python scripts/data/mmar/evaluate.py \
        --model intfloat/multilingual-e5-small --control question-only
    uv run --no-sync python scripts/data/mmar/evaluate.py \
        --model laion/clap-htsat-fused --control matched

Each run writes `<control>__<model>/rows.csv` and `summary.json` under
`--output-dir`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import Audio, Dataset, load_dataset

import mteb

TASK_NAME = "MMARAT2TReranking"
CONTROLS = ("matched", "question-only", "shuffled-audio")


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _derangement(size: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    while True:
        order = list(range(size))
        rng.shuffle(order)
        if all(index != target for index, target in enumerate(order)):
            return order


def _shuffle_audio(queries: Dataset, seed: int) -> Dataset:
    raw = queries.cast_column("audio", Audio(decode=False))
    audio = raw["audio"]
    order = _derangement(len(audio), seed)
    shuffled = Dataset.from_dict(
        {
            "id": raw["id"],
            "text": raw["text"],
            "audio": [audio[index] for index in order],
        }
    )
    return shuffled.cast_column("audio", Audio())


def static_checks(split: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict]]:
    """Model free shortcut checks over questions and options."""
    corpus = {row["id"]: row["text"] for row in split["corpus"]}
    questions = dict(zip(split["queries"]["id"], split["queries"]["text"], strict=True))
    per_query = {}
    counts: Counter[str] = Counter()
    chance = 0.0
    for query_id, candidates in split["top_ranked"].items():
        gold = next(iter(split["relevant_docs"][query_id]))
        question = _fold(questions[query_id])
        contained = [doc for doc in candidates if _fold(corpus[doc]) in question]
        lengths = {doc: len(corpus[doc]) for doc in candidates}
        longest = [doc for doc in candidates if lengths[doc] == max(lengths.values())]
        shortest = [doc for doc in candidates if lengths[doc] == min(lengths.values())]
        row = {
            "num_options": len(candidates),
            "gold_in_question": gold in contained,
            "only_gold_in_question": contained == [gold],
            "options_in_question": len(contained),
            "gold_is_unique_longest": longest == [gold],
            "gold_is_unique_shortest": shortest == [gold],
        }
        per_query[query_id] = row
        chance += 1 / len(candidates)
        for key in (
            "gold_in_question",
            "only_gold_in_question",
            "gold_is_unique_longest",
            "gold_is_unique_shortest",
        ):
            counts[key] += row[key]
        counts["some_distractor_in_question_but_not_gold"] += bool(
            contained and gold not in contained
        )
    total = len(per_query)
    summary = {
        "num_queries": total,
        "chance_accuracy": chance / total,
        "options_per_query": dict(
            sorted(Counter(row["num_options"] for row in per_query.values()).items())
        ),
        "counts": dict(counts),
        "rates": {key: value / total for key, value in counts.items()},
    }
    return summary, per_query


def _breakdown(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row["correct"])
    return {
        name: {"n": len(values), "accuracy": sum(values) / len(values)}
        for name, values in sorted(groups.items())
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the static checks and, when a model is given, one scored control."""
    started = time.time()
    task = mteb.get_task(TASK_NAME)
    task.load_data()
    split = task.dataset["default"]["test"]
    static_summary, static_rows = static_checks(split)
    summary: dict[str, Any] = {
        "task": TASK_NAME,
        "dataset": task.metadata.dataset,
        "static": static_summary,
        "parameters": {k: str(v) for k, v in vars(args).items()},
    }
    rows = [{"query_id": query_id} | row for query_id, row in static_rows.items()]

    name = "static"
    if args.model:
        name = f"{args.control}__{args.model.replace('/', '__')}"
        if args.control == "question-only":
            split["queries"] = split["queries"].remove_columns("audio")
        elif args.control == "shuffled-audio":
            split["queries"] = _shuffle_audio(split["queries"], args.seed)

        model_kwargs = {"device": args.device} if args.device else {}
        model = mteb.get_model(args.model, revision=args.revision, **model_kwargs)
        with tempfile.TemporaryDirectory() as prediction_dir:
            results = mteb.evaluate(
                model,
                task,
                cache=None,
                overwrite_strategy="always",
                prediction_folder=prediction_dir,
                encode_kwargs={"batch_size": args.batch_size},
            )
            prediction_file = Path(prediction_dir) / f"{TASK_NAME}_predictions.json"
            predictions = json.loads(prediction_file.read_text())["default"]["test"]

        metadata = {}
        if args.metadata:
            meta = task.metadata.dataset
            metadata = {
                row["query_id"]: row
                for row in load_dataset(
                    meta["path"], "metadata", revision=meta["revision"], split="test"
                )
            }

        for row in rows:
            query_id = row["query_id"]
            scores = predictions[query_id]
            gold = next(iter(split["relevant_docs"][query_id]))
            best = max(scores.values())
            winners = [doc for doc, score in scores.items() if score == best]
            row["correct"] = int(winners == [gold])
            row["tied_top"] = len(winners)
            row["gold_score"] = scores[gold]
            row["best_score"] = best
            if metadata:
                row["modality"] = metadata[query_id]["modality"]
                row["category"] = metadata[query_id]["category"]

        correct = sum(row["correct"] for row in rows)
        summary["model"] = {
            "name": model.mteb_model_meta.name,
            "revision": model.mteb_model_meta.revision,
            "control": args.control,
            "mteb_main_score": results[0].get_score(),
            "mteb_scores": results[0].scores["test"][0],
            "correct": correct,
            "accuracy_strict_ties_wrong": correct / len(rows),
            "queries_with_tied_top": sum(row["tied_top"] > 1 for row in rows),
            "by_num_options": _breakdown(rows, "num_options"),
        }
        if metadata:
            summary["model"]["by_modality"] = _breakdown(rows, "modality")
            summary["model"]["by_category"] = _breakdown(rows, "category")

    summary["elapsed_seconds"] = time.time() - started
    output_dir = args.output_dir / name
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "rows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    """Parse arguments and print the run summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="MTEB model name. Omit for static checks only")
    parser.add_argument("--revision")
    parser.add_argument("--control", choices=CONTROLS, default="matched")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-metadata",
        dest="metadata",
        action="store_false",
        help="Skip the per modality and per category breakdown",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/mmar/evaluate")
    )
    summary = run(parser.parse_args())
    summary.pop("parameters")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
