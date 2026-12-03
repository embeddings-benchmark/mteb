"""Scored controls for MMAUProAT2TReranking through `mteb.evaluate`.

- `matched`: the task as shipped.
- `question-only`: the audio column is removed, so only the question is encoded.
- `shuffled-audio`: every question is paired with the clip of another question.

Example:
    python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano \
        --control=shuffled-audio --log-dir=results/mmau_pro/controls
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from datasets import Audio, Dataset

import mteb

TASK_NAME = "MMAUProAT2TReranking"
CONTROLS = ("matched", "question-only", "shuffled-audio")


def _shuffle_audio(queries: Dataset, seed: int) -> Dataset:
    """Give every query the clip of another query with different audio bytes."""
    raw = queries.cast_column("audio", Audio(decode=False))
    audio = raw["audio"]
    keys = [item["path"] or hash(item["bytes"]) for item in audio]
    rng = random.Random(seed)
    order = list(range(len(audio)))
    while True:
        rng.shuffle(order)
        if all(keys[index] != keys[target] for index, target in enumerate(order)):
            break
    columns = {name: raw[name] for name in raw.column_names if name != "audio"}
    columns["audio"] = [audio[index] for index in order]
    return Dataset.from_dict(columns).cast_column("audio", Audio())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--control", choices=CONTROLS, default="matched")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    task = mteb.get_task(TASK_NAME)
    task.load_data()
    split = task.dataset["default"]["test"]
    if args.control == "question-only":
        split["queries"] = split["queries"].remove_columns("audio")
    elif args.control == "shuffled-audio":
        split["queries"] = _shuffle_audio(split["queries"], args.seed)

    model_kwargs = {"device": args.device} if args.device else {}
    model = mteb.get_model(args.model, **model_kwargs)
    out_dir = args.log_dir / f"{args.control}__{args.model.replace('/', '__')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mteb.evaluate(
        model,
        task,
        cache=None,
        overwrite_strategy="always",
        prediction_folder=out_dir,
        encode_kwargs={"batch_size": args.batch_size},
    )
    predictions = json.loads((out_dir / f"{TASK_NAME}_predictions.json").read_text())[
        "default"
    ]["test"]
    relevant = split["relevant_docs"]
    rows = []
    for query_id, scores in predictions.items():
        top = max(scores, key=scores.get)
        rows.append(
            {
                "query_id": query_id,
                "predicted": top,
                "correct": int(relevant[query_id].get(top, 0) > 0),
            }
        )
    with (out_dir / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    correct = sum(row["correct"] for row in rows)
    summary = {
        "task": TASK_NAME,
        "dataset": task.metadata.dataset,
        "parameters": {key: str(value) for key, value in vars(args).items()},
        "queries": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 5),
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
