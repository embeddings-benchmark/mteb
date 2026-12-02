"""Run the random and CLAP baselines and verify what reaches CLAP's audio tower."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from datasets import Audio, Dataset
from scipy.optimize import linear_sum_assignment

import mteb

TASK = "HumMusQAAT2TReranking"
CLAP = "laion/clap-htsat-fused"
SHUFFLE_SEED = 42


def _shuffled_indices(track_ids: list[str]) -> list[int]:
    tracks = np.asarray(track_ids)
    same_track = tracks[:, None] == tracks[None, :]
    costs = np.random.default_rng(SHUFFLE_SEED).random(same_track.shape)
    costs[same_track] = np.inf
    _, permutation = linear_sum_assignment(costs)
    return permutation.tolist()


def _count_correct(
    prediction_file: Path,
    top_ranked: dict[str, list[str]],
    relevant_docs: dict[str, dict[str, int]],
) -> int:
    saved = json.loads(prediction_file.read_text(encoding="utf-8"))
    scores_by_query = saved["default"]["test"]
    if scores_by_query.keys() != top_ranked.keys():
        raise ValueError("Predictions do not cover the exact question set")

    correct = 0
    for query_id, scores in scores_by_query.items():
        if scores.keys() != set(top_ranked[query_id]) or len(scores) != 4:
            raise ValueError(f"Invalid scoring candidate set for {query_id}")
        ranking = sorted(
            scores, key=lambda doc_id: (scores[doc_id], doc_id), reverse=True
        )
        if scores[ranking[0]] == scores[ranking[1]]:
            raise ValueError(
                f"Top score tied for {query_id}; check the evaluator's tie rule"
            )
        correct += ranking[0] in relevant_docs[query_id]
    return correct


def run(excerpts: Path, output: Path, device: str) -> None:
    """Run the four conditions on the same candidates and qrels."""
    torch.set_num_threads(4)
    with excerpts.open(newline="", encoding="utf-8") as file:
        provenance = {row["query_id"]: row for row in csv.DictReader(file)}

    task = mteb.get_task(TASK)
    task.load_data()
    split = task.dataset["default"]["test"]
    queries = split["queries"]
    query_ids = list(queries["id"])
    rows = [provenance[query_id] for query_id in query_ids]
    if len(query_ids) != 82 or set(query_ids) != provenance.keys():
        raise ValueError("Expected all 82 audited queries")
    audio = list(queries.cast_column("audio", Audio(decode=False))["audio"])
    for clip, row in zip(audio, rows, strict=True):
        if (
            clip["path"] is not None
            or hashlib.sha256(clip["bytes"]).hexdigest() != row["audio_sha256"]
        ):
            raise ValueError(
                f"Task audio differs from the audit for {row['source_id']}"
            )

    top_ranked = split["top_ranked"]
    if top_ranked is None:
        raise ValueError("Missing per-query rankings")
    relevant_docs = split["relevant_docs"]
    gold_positions = Counter(
        top_ranked[qid].index(next(iter(relevant_docs[qid]))) + 1 for qid in query_ids
    )

    track_ids = [row["jamendo_id"] for row in rows]
    permutation = _shuffled_indices(track_ids)
    if any(track_ids[i] == track_ids[j] for i, j in enumerate(permutation)):
        raise ValueError("Shuffled audio must come from a different track")
    shuffled = Dataset.from_dict(
        {
            "id": query_ids,
            "text": list(queries["text"]),
            "audio": [audio[j] for j in permutation],
        },
        features=queries.features,
    )

    output.mkdir(parents=True, exist_ok=True)
    with (output / "shuffle.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["question_source_id", "audio_source_id", "question_track", "audio_track"]
        )
        writer.writerows(
            [rows[i]["source_id"], rows[j]["source_id"], track_ids[i], track_ids[j]]
            for i, j in enumerate(permutation)
        )

    clap = mteb.get_model(CLAP, device=device)
    extractor = clap.processor.feature_extractor
    get_input_mel = extractor._get_input_mel
    choose = np.random.choice
    audio_observations: list[dict[str, int | float | list[int]]] = []

    def observe_input(waveform, max_length, truncation, padding):
        offsets: list[int] = []

        def record_choice(values):
            selected = choose(values)
            offsets.append(int(selected))
            return selected

        with patch.object(np.random, "choice", side_effect=record_choice):
            mel, is_longer = get_input_mel(waveform, max_length, truncation, padding)
        if (
            truncation != "fusion"
            or not is_longer
            or len(offsets) != 3
            or mel.shape[0] != 4
        ):
            raise ValueError("Expected a full-audio mel view and three local crops")
        audio_observations.append(
            {
                "feature_extractor_samples": len(waveform),
                "feature_extractor_seconds": len(waveform) / extractor.sampling_rate,
                "sampling_rate_hz": extractor.sampling_rate,
                "mel_views": mel.shape[0],
                "local_chunk_seconds": max_length / extractor.sampling_rate,
                "crop_start_frames": offsets,
            }
        )
        return mel, is_longer

    scores = {
        "task": TASK,
        "shuffle_seed": SHUFFLE_SEED,
        "gold_position_counts": dict(sorted(gold_positions.items())),
        "models": {},
    }
    random_model = mteb.get_model("mteb/baseline-random-encoder", device="cpu")
    conditions = (
        ("random", random_model, queries),
        ("clap_question_only", clap, queries.remove_columns("audio")),
        ("clap_audio_question", clap, queries),
        ("clap_shuffled_audio", clap, shuffled),
    )
    for name, model, query_data in conditions:
        task.dataset = {"default": {"test": split | {"queries": query_data}}}
        task.data_loaded = True
        pred_dir = output / name
        pred_dir.mkdir(exist_ok=True)
        if name == "clap_audio_question":
            with patch.object(extractor, "_get_input_mel", side_effect=observe_input):
                results = _evaluate(model, task, pred_dir)
        else:
            results = _evaluate(model, task, pred_dir)

        task_result = results.task_results[0]
        accuracy = float(task_result.get_score())
        correct = _count_correct(
            pred_dir / f"{TASK}_predictions.json", top_ranked, relevant_docs
        )
        if abs(accuracy - correct / len(rows)) > 0.00001:
            raise ValueError("The saved predictions disagree with MTEB's accuracy")
        scores["models"][name] = {
            "model": results.model_name,
            "revision": results.model_revision,
            "correct": correct,
            "questions": len(rows),
            "accuracy_percent": 100 * correct / len(rows),
        }
        print(
            f"{name}: {correct}/{len(rows)} ({100 * correct / len(rows):.2f}%)",
            flush=True,
        )
        task_result.to_disk(pred_dir / "result.json")

    coverage = []
    for row, observation in zip(rows, audio_observations, strict=True):
        expected_at_48khz = float(row["decoded_seconds"]) * extractor.sampling_rate
        if abs(observation["feature_extractor_samples"] - expected_at_48khz) > 1:
            raise ValueError(
                f"Audio was shortened before fusion for {row['source_id']}"
            )
        coverage.append({"source_id": row["source_id"], **observation})

    (output / "clap_input_coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8"
    )
    (output / "scores.json").write_text(
        json.dumps(scores, indent=2) + "\n", encoding="utf-8"
    )


def _evaluate(model, task, prediction_dir: Path):
    return mteb.evaluate(
        model,
        task,
        cache=None,
        co2_tracker=False,
        prediction_folder=prediction_dir,
        encode_kwargs={"batch_size": 4, "show_progress_bar": False},
        show_progress_bar=False,
    )


def main() -> None:
    """Run the baselines from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args.excerpts, args.output, args.device)


if __name__ == "__main__":
    main()
