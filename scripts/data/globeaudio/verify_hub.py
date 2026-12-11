#!/usr/bin/env python3
"""Decode every clip of the pinned Hub dataset the way MTEB does and check the tables.

    python scripts/data/globeaudio/verify_hub.py

Writes `rows.jsonl` and `summary.json` to `results/globeaudio/verify_hub`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset

import mteb

TASK_NAME = "GlobeAudioAT2TReranking"


def main() -> None:
    """Decode all clips, compare them with the metadata, and log the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir", type=Path, default=Path("results/globeaudio/verify_hub")
    )
    args = parser.parse_args()
    started = time.time()
    task = mteb.get_task(TASK_NAME)
    meta = task.metadata.dataset
    metadata = {
        row["query_id"]: row
        for row in load_dataset(
            meta["path"], "metadata", revision=meta["revision"], split="test"
        )
    }
    rows = []
    for subset in task.metadata.eval_langs:
        tables = {
            name: load_dataset(
                meta["path"],
                f"{subset}-{name}",
                revision=meta["revision"],
                split="test",
            )
            for name in ("queries", "corpus", "qrels", "top_ranked")
        }
        corpus_ids = set(tables["corpus"]["id"])
        gold = dict(
            zip(tables["qrels"]["query-id"], tables["qrels"]["corpus-id"], strict=True)
        )
        candidates = dict(
            zip(
                tables["top_ranked"]["query-id"],
                tables["top_ranked"]["corpus-ids"],
                strict=True,
            )
        )
        for query in tables["queries"]:
            query_id = query["id"]
            samples = query["audio"].get_all_samples()
            duration = samples.data.shape[-1] / samples.sample_rate
            expected = metadata[query_id]
            options = candidates[query_id]
            rows.append(
                {
                    "query_id": query_id,
                    "subset": subset,
                    "duration_seconds": duration,
                    "sample_rate": samples.sample_rate,
                    "channels": samples.data.shape[0],
                    "audio_ok": bool(
                        samples.data.isfinite().all()
                        and abs(duration - expected["duration_seconds"]) < 0.06
                        and samples.sample_rate == expected["sample_rate"]
                    ),
                    "tables_ok": len(options) == len(set(options)) == 4
                    and options.count(gold[query_id]) == 1
                    and set(options) <= corpus_ids
                    and bool(query["text"]),
                }
            )
        print(subset, len(tables["queries"]), flush=True)
    summary = {
        "dataset": meta,
        "queries": len(rows),
        "audio_ok": sum(row["audio_ok"] for row in rows),
        "tables_ok": sum(row["tables_ok"] for row in rows),
        "by_subset": dict(Counter(row["subset"] for row in rows)),
        "hours": sum(row["duration_seconds"] for row in rows) / 3600,
        "elapsed_seconds": time.time() - started,
    }
    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / "rows.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    (args.log_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["audio_ok"] != len(rows) or summary["tables_ok"] != len(rows):
        raise SystemExit("verification failed")


if __name__ == "__main__":
    main()
