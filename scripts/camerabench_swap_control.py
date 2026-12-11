"""Swapped-video control for CameraBenchCaptionSwap.

Question: does a model that scores below chance on CameraBenchCaptionSwap use the video at all?

The task is run twice with the same model: once as built, and once with every query's video replaced by
the video of another query (the candidates stay with the original query). If the model ignores the video,
its picks and its accuracy barely change. If it reads the video, the picks change and the accuracy moves
towards chance. Per-query predictions are saved so the picks can be compared.

usage (from the repository root, inside a cinematic venv):
    PYTHONPATH=$PWD .venv-cinematic-<key>/bin/python scripts/camerabench_swap_control.py \
        --model Qwen/Qwen3-VL-Embedding-2B --batch_size 8 --output_folder swap-control

Prints one summary table and writes <output_folder>/<model>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import mteb

TASK = "CameraBenchCaptionSwap"


def top1(scores: dict[str, dict[str, float]]) -> dict[str, str]:
    # ties go to the highest doc id, as in mteb's own ranking; ids are shuffled positions, so this is neutral
    return {
        q: max(docs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        for q, docs in scores.items()
    }


def run(
    model, task, folder: Path, batch_size: int, num_proc: int
) -> dict[str, dict[str, float]]:
    mteb.evaluate(
        model,
        task,
        cache=None,
        overwrite_strategy="always",
        prediction_folder=folder,
        encode_kwargs={"batch_size": batch_size},
        num_proc=num_proc,
        show_progress_bar=False,
    )
    preds = json.loads((folder / f"{TASK}_predictions.json").read_text())
    return preds["default"]["test"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_proc", type=int, default=1)
    parser.add_argument("--output_folder", default="swap-control")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = Path(args.output_folder) / re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    out.mkdir(parents=True, exist_ok=True)

    model = mteb.get_model(args.model, device=args.device)
    task = mteb.get_task(TASK)
    task.load_data()
    split = task.dataset["default"]["test"]
    gold = {q: next(iter(d)) for q, d in split["relevant_docs"].items()}
    pool = {q: len(d) for q, d in split["top_ranked"].items()}
    chance = float(np.mean([1 / n for n in pool.values()]))

    real = top1(run(model, task, out / "real", args.batch_size, args.num_proc))

    # Same candidates, but each query now carries the video of the query half a dataset away.
    queries = split["queries"]
    n = len(queries)
    order = [(i + n // 2) % n for i in range(n)]
    shifted = queries.select(order).remove_columns("id")
    split["queries"] = shifted.add_column("id", queries["id"])
    swapped = top1(run(model, task, out / "swapped", args.batch_size, args.num_proc))

    qids = list(gold)
    # direction-balanced accuracy: both directions of every axis count equally (the task's main score)
    bal_real = task.balanced_accuracy({q: real[q] == gold[q] for q in qids})
    bal_swap = task.balanced_accuracy({q: swapped[q] == gold[q] for q in qids})
    acc_real = float(np.mean([real[q] == gold[q] for q in qids]))
    acc_swap = float(np.mean([swapped[q] == gold[q] for q in qids]))
    agree = float(np.mean([real[q] == swapped[q] for q in qids]))
    # If the video were ignored, picks under a different video would be identical for every query.
    summary = {
        "model": args.model,
        "n_queries": len(qids),
        "chance": chance,
        "accuracy_real_video": acc_real,
        "accuracy_swapped_video": acc_swap,
        "balanced_accuracy_real_video": bal_real,
        "balanced_accuracy_swapped_video": bal_swap,
        "same_pick_real_vs_swapped": agree,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(
        "\nReading it: same_pick near 1.0 and the two accuracies equal -> the video is ignored. "
        "Accuracy_real clearly above accuracy_swapped -> the video is used."
    )


if __name__ == "__main__":
    main()
