"""Run 2M-Belebele and its audio controls through the MTEB evaluator."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from datasets import Audio
from torch.utils.data import DataLoader

import mteb
from mteb.models.model_implementations.voiceclap_models import VoiceCLAPSmallWrapper
from mteb.tasks.reranking.multilingual._belebele_audio_data import (
    SAMPLE_RATE,
    SOURCE_SIZES,
)

if TYPE_CHECKING:
    from datasets import Dataset

    from mteb.abstasks.retrieval import AbsTaskRetrieval

    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.types._encoder_io import AudioInput

RANDOM = "mteb/baseline-random-encoder"
VOICECLAP = "VoiceNet/voiceclap-small"
CONDITIONS = ("matched", "question-only", "shuffled")


def _paths(queries: Dataset) -> list[str]:
    return [
        row["path"]
        for row in queries.cast_column("audio", Audio(decode=False))["audio"]
    ]


class _PassageCachedVoiceCLAP(VoiceCLAPSmallWrapper):
    """Reuse the registered encoder's audio embedding across questions and controls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._passages: dict[str, np.ndarray] = {}

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        dataset = cast("Dataset", inputs.dataset)
        paths = _paths(dataset)
        missing = {
            path: i for i, path in enumerate(paths) if path not in self._passages
        }
        if missing:
            unique_clips = DataLoader(
                dataset.select(list(missing.values())).select_columns(["audio"]),
                batch_size=inputs.batch_size,
            )
            embeddings = super().get_audio_embeddings(
                unique_clips, show_progress_bar=show_progress_bar, **kwargs
            )
            self._passages.update(zip(missing, embeddings, strict=True))
        return np.stack([self._passages[path] for path in paths])


def _set_condition(split: RetrievalSplitData, condition: str, seed: int) -> None:
    queries = split["queries"]
    if condition == "question-only":
        split["queries"] = queries.remove_columns("audio")
    elif condition == "shuffled":
        original = _paths(queries)
        shuffled = sorted(set(original))
        if len(shuffled) < 2:
            raise ValueError("Shuffled audio requires at least two distinct passages")
        np.random.default_rng(seed).shuffle(shuffled)
        remapped = dict(zip(shuffled, shuffled[1:] + shuffled[:1], strict=True))
        split["queries"] = (
            queries.remove_columns("audio")
            .add_column("audio", [remapped[path] for path in original])
            .cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
        )


def _truncated_passages(split: RetrievalSplitData, limit: float) -> dict[str, int]:
    paths = _paths(split["queries"])
    truncated = {}
    for path in set(paths):
        with wave.open(path, "rb") as recording:
            truncated[path] = recording.getnframes() > limit * recording.getframerate()
    return {
        "passages": sum(truncated.values()),
        "questions": sum(truncated[path] for path in paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(RANDOM, VOICECLAP), default=VOICECLAP)
    parser.add_argument(
        "--language", choices=SOURCE_SIZES, nargs="+", default=list(SOURCE_SIZES)
    )
    parser.add_argument("--condition", choices=CONDITIONS, nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_meta = mteb.get_model_meta(args.model)
    if args.model == VOICECLAP:
        model = model_meta.model_copy(
            update={"loader": _PassageCachedVoiceCLAP}
        ).load_model(device=args.device)
    else:
        model = model_meta.load_model()

    results: dict[str, Any] = {
        "model": args.model,
        "model_revision": model_meta.revision,
        "chance": 0.25,
        "shuffle_seed": args.seed,
        "batch_size": args.batch_size,
        "runs": {},
    }
    conditions = args.condition or (
        CONDITIONS if args.model == VOICECLAP else ("matched",)
    )
    audio_limit = (
        model.max_audio_length_seconds
        if isinstance(model, _PassageCachedVoiceCLAP)
        else None
    )
    for condition in conditions:
        task = cast(
            "AbsTaskRetrieval",
            mteb.get_task("BelebeleAT2TReranking", hf_subsets=args.language),
        )
        task.load_data()
        truncation: dict[str, dict[str, int]] = {}
        for subset in args.language:
            split = task.dataset[subset]["test"]
            _set_condition(split, condition, args.seed)
            if audio_limit is not None and condition != "question-only":
                truncation[subset] = _truncated_passages(split, audio_limit)
        result = mteb.evaluate(
            model,
            task,
            cache=None,
            co2_tracker=False,
            encode_kwargs={"batch_size": args.batch_size},
        )[0]
        results["runs"][condition] = {
            "accuracy": {
                score["hf_subset"]: score["accuracy"] for score in result.scores["test"]
            },
            "truncated_at_seconds": audio_limit if truncation else None,
            "truncated": truncation,
            "mteb_result": result.model_dump(mode="json"),
        }
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(condition, results["runs"][condition]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
