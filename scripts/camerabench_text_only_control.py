"""Constant-video (text-only) control for CameraBenchCaptionSwap.

Question: how much of a model's CaptionSwap accuracy comes from the captions alone?

Every query's video is replaced by the SAME video (the first query's), so the video carries no information
about the right caption. Whatever accuracy remains is the model's caption-side bias (fluency, wording,
direction prior) and cannot come from reading the motion. Compare with the real-video accuracy:
  - constant-video accuracy near the real-video accuracy -> the score is mostly caption-side;
  - constant-video accuracy near 0.5 -> the real-video score is not explained by the captions.
Unlike the swapped-video control, this one does not depend on the direction balance of the gold captions
in the swapped clips, because the video is the same for every query.

If the real-video predictions of the earlier swap control exist (<swap_folder>/<model>/real/), the picks are
also compared with them (same-pick rate and a paired discordant count).

usage (from the repository root, inside a cinematic venv):
    PYTHONPATH=$PWD .venv-cinematic-<key>/bin/python scripts/camerabench_text_only_control.py \
        --model google/videoprism-lvt-large-f8r288 --batch_size 4 --output_folder text-only-control

Writes <output_folder>/<model>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import mteb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camerabench_swap_control import TASK, run, top1  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_proc", type=int, default=1)
    parser.add_argument("--output_folder", default="text-only-control")
    parser.add_argument(
        "--swap_folder",
        default="swap-control-twoway",
        help="folder of the swapped-video control; its real-video predictions are reused if present",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    name = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    out = Path(args.output_folder) / name
    out.mkdir(parents=True, exist_ok=True)

    model = mteb.get_model(args.model, device=args.device)
    task = mteb.get_task(TASK)
    task.load_data()
    split = task.dataset["default"]["test"]
    gold = {q: next(iter(d)) for q, d in split["relevant_docs"].items()}
    chance = float(np.mean([1 / len(d) for d in split["top_ranked"].values()]))

    # Every query carries the video of query 0; the candidates stay with the original query.
    queries = split["queries"]
    n = len(queries)
    constant = queries.select([0] * n).remove_columns("id")
    split["queries"] = constant.add_column("id", queries["id"])
    picks = top1(run(model, task, out / "constant", args.batch_size, args.num_proc))

    qids = list(gold)
    acc = float(np.mean([picks[q] == gold[q] for q in qids]))
    summary = {
        "model": args.model,
        "n_queries": len(qids),
        "chance": chance,
        "accuracy_constant_video": acc,
        # both directions of every axis count equally (the task's main score)
        "balanced_accuracy_constant_video": task.balanced_accuracy(
            {q: picks[q] == gold[q] for q in qids}
        ),
    }

    real_file = Path(args.swap_folder) / name / "real" / f"{TASK}_predictions.json"
    real = (
        top1(json.loads(real_file.read_text())["default"]["test"])
        if real_file.exists()
        else None
    )
    if real is not None and set(real) != set(qids):
        summary["note"] = (
            f"{real_file} is from a different version of the task (other query ids); ignored"
        )
        real = None
    if real is not None:
        right_real = np.array([real[q] == gold[q] for q in qids])
        right_const = np.array([picks[q] == gold[q] for q in qids])
        summary.update(
            {
                "accuracy_real_video": float(right_real.mean()),
                "balanced_accuracy_real_video": task.balanced_accuracy(
                    {q: real[q] == gold[q] for q in qids}
                ),
                "same_pick_real_vs_constant": float(
                    np.mean([real[q] == picks[q] for q in qids])
                ),
                # in a two-way task, differing picks mean exactly one of the two is right
                "real_right_constant_wrong": int((right_real & ~right_const).sum()),
                "real_wrong_constant_right": int((~right_real & right_const).sum()),
            }
        )
    elif "note" not in summary:
        summary["note"] = (
            f"no real-video predictions at {real_file}; only the constant-video accuracy is reported"
        )

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
