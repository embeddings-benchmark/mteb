"""Scored controls for the MMAU-Pro reranking tasks through `mteb.evaluate`.

- `matched`: the task as shipped.
- `question-only`: the audio column is removed, so only the question is encoded.
- `shuffled-audio`: every question is paired with the clip of another question.

Accuracy is also reported by clip duration bucket and by source category, and
the summary records how much of each clip the model wrapper encodes.

Example:
    python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano \
        --task=MMAUProMiniAT2TReranking --control=shuffled-audio --log-dir=results/mmau_pro/controls
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from datasets import Dataset, concatenate_datasets, load_dataset

import mteb

TASK_NAMES = ("MMAUProAT2TReranking", "MMAUProMiniAT2TReranking")
CONTROLS = ("matched", "question-only", "shuffled-audio")
DURATION_BUCKETS = (("at most 60 s", 60.0), ("60 s to 3 min", 180.0))
LONGEST_BUCKET = "over 3 min"


def duration_bucket(seconds: float) -> str:
    """Name the duration bucket of a clip."""
    for name, upper in DURATION_BUCKETS:
        if seconds <= upper:
            return name
    return LONGEST_BUCKET


def audio_window_seconds(model: object) -> float | str:
    """Return how many seconds of a clip the wrapper passes to the model."""
    if (samples := getattr(model, "max_audio_length", None)) is not None:
        return samples / model.sampling_rate
    if (samples := getattr(model, "max_samples", None)) is not None:
        return samples / (getattr(model, "target_sampling_rate", None) or 16000)
    extractor = getattr(getattr(model, "processor", None), "feature_extractor", None)
    if getattr(extractor, "truncation", None) == "fusion":
        # CLAP fusion: the whole clip shrunk into one window plus three crops.
        window = extractor.nb_max_samples / extractor.sampling_rate
        return f"whole clip, fused into {window:g} s windows"
    return "not capped by the wrapper"


def _accuracy(rows: list[dict], key: str) -> dict[str, dict[str, float]]:
    groups: dict[str, list[int]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row["correct"])
    return {
        name: {
            "queries": len(values),
            "correct": sum(values),
            "accuracy": round(sum(values) / len(values), 5),
        }
        for name, values in sorted(groups.items(), key=lambda item: str(item[0]))
    }


def _shuffle_audio(queries: Dataset, audio_keys: dict[str, str], seed: int) -> Dataset:
    """Pair every question with the clip of another question with other audio.

    The audio column stays where it is and the small text columns are permuted,
    so no audio bytes are loaded or rewritten.
    """
    ids = queries["id"]
    keys = [audio_keys[query_id] for query_id in ids]
    rng = random.Random(seed)
    order = list(range(len(ids)))
    while True:
        rng.shuffle(order)
        if all(keys[index] != keys[target] for index, target in enumerate(order)):
            break
    # Question `index` is scored with the clip in row `order[index]`.
    source = dict(zip(order, range(len(order)), strict=True))
    text_columns = [name for name in queries.column_names if name != "audio"]
    columns = {name: queries[name] for name in text_columns}
    shuffled = Dataset.from_dict(
        {
            name: [values[source[row]] for row in range(len(ids))]
            for name, values in columns.items()
        },
        features=queries.select_columns(text_columns).features,
    )
    return concatenate_datasets([shuffled, queries.select_columns(["audio"])], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", choices=TASK_NAMES, default=TASK_NAMES[0])
    parser.add_argument("--control", choices=CONTROLS, default="matched")
    parser.add_argument(
        "--shard",
        default="0/1",
        help="i/n scores only the i-th of n contiguous blocks of queries, so that "
        "a slow model can be split over machines. Accuracy is per query, so "
        "shards add up. Blocks are contiguous because a scattered selection "
        "would make `datasets` rewrite the audio.",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=0,
        help="Score only the last N queries of the dataset, for example the "
        "queries added by a later build. Their candidates are their own "
        "options, so the counts can be added to those of an earlier run.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    task = mteb.get_task(args.task)
    task.load_data()
    split = task.dataset["default"]["test"]
    metadata = {
        row["query-id"]: row
        for row in load_dataset(
            task.metadata.dataset["path"],
            "metadata",
            revision=task.metadata.dataset["revision"],
            split="test",
        )
    }
    shard_index, num_shards = (int(part) for part in args.shard.split("/"))
    if num_shards > 1:
        total = len(split["queries"])
        split["queries"] = split["queries"].select(
            range(
                shard_index * total // num_shards,
                (shard_index + 1) * total // num_shards,
            )
        )
        keep = set(split["queries"]["id"])
        for name in ("relevant_docs", "top_ranked"):
            split[name] = {k: v for k, v in split[name].items() if k in keep}
    if args.tail:
        total = len(split["queries"])
        split["queries"] = split["queries"].select(range(total - args.tail, total))
        keep = set(split["queries"]["id"])
        for name in ("relevant_docs", "top_ranked"):
            split[name] = {k: v for k, v in split[name].items() if k in keep}
    if args.control == "question-only":
        split["queries"] = split["queries"].remove_columns("audio")
    elif args.control == "shuffled-audio":
        audio_keys = {key: row["source_sha256"] for key, row in metadata.items()}
        split["queries"] = _shuffle_audio(split["queries"], audio_keys, args.seed)

    model_kwargs = {"device": args.device} if args.device else {}
    model = mteb.get_model(args.model, **model_kwargs)
    out_dir = args.log_dir / f"{args.control}__{args.model.replace('/', '__')}"
    if num_shards > 1:
        out_dir = out_dir / f"shard_{shard_index}_of_{num_shards}"
    if args.tail:
        out_dir = out_dir / f"tail_{args.tail}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = mteb.evaluate(
        model,
        task,
        cache=None,
        overwrite_strategy="always",
        prediction_folder=out_dir,
        encode_kwargs={"batch_size": args.batch_size},
    )
    predictions = json.loads((out_dir / f"{args.task}_predictions.json").read_text())[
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
                "category": metadata[query_id]["category"],
                "duration_seconds": metadata[query_id]["duration_seconds"],
                "duration_bucket": duration_bucket(
                    metadata[query_id]["duration_seconds"]
                ),
                "num_options": len(split["top_ranked"][query_id]),
                "trend_template": bool(metadata[query_id].get("trend_template")),
            }
        )
    with (out_dir / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    correct = sum(row["correct"] for row in rows)
    summary = {
        "task": args.task,
        "dataset": task.metadata.dataset,
        "parameters": {key: str(value) for key, value in vars(args).items()},
        "queries": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 5),
        "mteb_main_score": result.task_results[0].get_score(),
        "audio_window_seconds": audio_window_seconds(model),
        "expected_chance_accuracy": round(
            sum(1 / row["num_options"] for row in rows) / len(rows), 5
        ),
        "by_trend_template": _accuracy(rows, "trend_template"),
        "by_num_options": _accuracy(rows, "num_options"),
        "by_duration_bucket": _accuracy(rows, "duration_bucket"),
        "by_category": _accuracy(rows, "category"),
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
