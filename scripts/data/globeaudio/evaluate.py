#!/usr/bin/env python3
"""Score GlobeAudioAT2TReranking with a model and with controls that expose shortcuts.

Four controls share the same candidates and qrels:

- `matched`: the query is the audio clip and the question (the real task).
- `question-only`: the audio column is removed, so only the question is encoded.
  A score far above chance means the options can be guessed without listening.
- `shuffled-audio`: every question is paired with the clip of another question
  of the same language.
- `no-question`: every question is replaced by an empty string, so the query
  carries only the clip. The task type requires a text column, so it stays.

Without `--model` only the model free checks run (answer strings contained in
the question, option length heuristics, candidate position, and how well the
answer can be guessed from how often an option string is correct elsewhere).

    python scripts/data/globeaudio/evaluate.py
    python scripts/data/globeaudio/evaluate.py --model=intfloat/multilingual-e5-small --control=question-only
    python scripts/data/globeaudio/evaluate.py --model=jinaai/jina-embeddings-v5-omni-nano --control=matched --batch-size=4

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

TASK_NAME = "GlobeAudioAT2TReranking"
CONTROLS = ("matched", "question-only", "shuffled-audio", "no-question")


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _shuffle_audio(queries: Dataset, seed: int) -> Dataset:
    """Give every query the clip of another query of the same subset."""
    raw = queries.cast_column("audio", Audio(decode=False))
    audio = raw["audio"]
    rng = random.Random(seed)
    order = list(range(len(audio)))
    while True:
        rng.shuffle(order)
        if all(index != target for index, target in enumerate(order)):
            break
    columns = {name: raw[name] for name in raw.column_names if name != "audio"}
    columns["audio"] = [audio[index] for index in order]
    return Dataset.from_dict(columns).cast_column("audio", Audio())


def static_checks(subset: str, split: dict[str, Any]) -> list[dict[str, Any]]:
    """Model free shortcut checks over the questions and options of one subset."""
    corpus = {row["id"]: row["text"] for row in split["corpus"]}
    questions = dict(zip(split["queries"]["id"], split["queries"]["text"], strict=True))
    shown: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for query_id, candidates in split["top_ranked"].items():
        shown.update(candidates)
        correct[next(iter(split["relevant_docs"][query_id]))] += 1
    rows = []
    for query_id, candidates in split["top_ranked"].items():
        gold = next(iter(split["relevant_docs"][query_id]))
        question = _fold(questions[query_id])
        contained = [doc for doc in candidates if _fold(corpus[doc]) in question]
        lengths = {doc: len(corpus[doc]) for doc in candidates}
        longest = [doc for doc in candidates if lengths[doc] == max(lengths.values())]
        shortest = [doc for doc in candidates if lengths[doc] == min(lengths.values())]
        # How often each option is the answer in all other queries of the subset.
        prior = {
            doc: (correct[doc] - (doc == gold) + 0.25) / shown[doc]
            for doc in candidates
        }
        favoured = [doc for doc in candidates if prior[doc] == max(prior.values())]
        rows.append(
            {
                "query_id": query_id,
                "subset": subset,
                "num_options": len(candidates),
                "gold_position": candidates.index(gold),
                "gold_in_question": gold in contained,
                "only_gold_in_question": contained == [gold],
                "gold_is_unique_longest": longest == [gold],
                "gold_is_unique_shortest": shortest == [gold],
                "option_prior_expected_correct": (gold in favoured) / len(favoured),
                "options_shared_with_other_queries": sum(
                    shown[doc] > 1 for doc in candidates
                ),
            }
        )
    return rows


def _static_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    keys = (
        "gold_in_question",
        "only_gold_in_question",
        "gold_is_unique_longest",
        "gold_is_unique_shortest",
        "option_prior_expected_correct",
    )
    return {
        "num_queries": total,
        "chance_accuracy": sum(1 / row["num_options"] for row in rows) / total,
        "gold_position": dict(
            sorted(Counter(r["gold_position"] for r in rows).items())
        ),
        "rates": {key: sum(row[key] for row in rows) / total for key in keys},
        "queries_sharing_an_option": sum(
            row["options_shared_with_other_queries"] > 0 for row in rows
        ),
    }


def _breakdown(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row["correct"])
    return {
        name: {
            "n": len(values),
            "correct": sum(values),
            "accuracy": sum(values) / len(values),
        }
        for name, values in sorted(groups.items())
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the static checks and, when a model is given, one scored control."""
    started = time.time()
    task = mteb.get_task(TASK_NAME)
    task.load_data()
    subsets = list(task.metadata.eval_langs)
    rows = []
    static: dict[str, Any] = {}
    for subset in subsets:
        subset_rows = static_checks(subset, task.dataset[subset]["test"])
        static[subset] = _static_summary(subset_rows)
        rows.extend(subset_rows)
    static["all"] = _static_summary(rows)
    summary: dict[str, Any] = {
        "task": TASK_NAME,
        "dataset": task.metadata.dataset,
        "static": static,
        "parameters": {k: str(v) for k, v in vars(args).items()},
    }

    name = "static"
    if args.model:
        name = f"{args.control}__{args.model.replace('/', '__')}"
        for subset in subsets:
            split = task.dataset[subset]["test"]
            if args.control == "question-only":
                split["queries"] = split["queries"].remove_columns("audio")
            elif args.control == "no-question":
                queries = split["queries"].remove_columns("text")
                split["queries"] = queries.add_column("text", [""] * len(queries))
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
            predictions = json.loads(prediction_file.read_text())

        meta = task.metadata.dataset
        metadata = {
            row["query_id"]: row
            for row in load_dataset(
                meta["path"], "metadata", revision=meta["revision"], split="test"
            )
        }
        for row in rows:
            query_id, subset = row["query_id"], row["subset"]
            scores = predictions[subset]["test"][query_id]
            gold = next(iter(task.dataset[subset]["test"]["relevant_docs"][query_id]))
            best = max(scores.values())
            winners = [doc for doc, score in scores.items() if score == best]
            row["correct"] = int(winners == [gold])
            row["tied_top"] = len(winners)
            row["gold_score"] = scores[gold]
            row["best_score"] = best
            row["question_type"] = metadata[query_id]["question_type"]
            row["source_codec"] = metadata[query_id]["source_codec"]

        correct = sum(row["correct"] for row in rows)
        result = results[0]
        summary["model"] = {
            "name": model.mteb_model_meta.name,
            "revision": model.mteb_model_meta.revision,
            "control": args.control,
            "mteb_main_score": result.get_score(),
            "mteb_scores_by_subset": {
                item["hf_subset"]: item["main_score"] for item in result.scores["test"]
            },
            "correct": correct,
            "accuracy_strict_ties_wrong": correct / len(rows),
            "queries_with_tied_top": sum(row["tied_top"] > 1 for row in rows),
            "by_subset": _breakdown(rows, "subset"),
            "by_question_type": _breakdown(rows, "question_type"),
            "by_source_codec": _breakdown(rows, "source_codec"),
            "by_subset_and_question_type": {
                subset: _breakdown(
                    [row for row in rows if row["subset"] == subset], "question_type"
                )
                for subset in subsets
            },
        }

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
        "--output-dir", type=Path, default=Path("results/globeaudio/evaluate")
    )
    summary = run(parser.parse_args())
    summary.pop("parameters")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
