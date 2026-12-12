#!/usr/bin/env python3
"""Build ADVANCE-A2I and ADVANCE-I2A retrieval datasets.

Reshapes ``blanchon/ADVANCE`` into BEIR-style corpus/queries/qrels datasets.
Rows whose audio paths share a source recording ID are siblings; every
sibling-to-sibling pair is marked relevant in both retrieval directions so
that augmented variants are not treated as false negatives.

By default, the generated datasets are saved locally. Pass ``--push`` to
publish each config to the corresponding Hub repository.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from datasets import Audio, Dataset, DatasetDict, Sequence, load_dataset

_SOURCE = "blanchon/ADVANCE"
_REPOS = {
    "a2i": "yaswanth169/ADVANCE-A2I",
    "i2a": "yaswanth169/ADVANCE-I2A",
}


def _single_audio(
    audio: dict[str, object] | list[dict[str, object]],
) -> dict[str, object]:
    """Flatten the source dataset's singleton audio sequence into one item."""
    if isinstance(audio, list):
        if len(audio) != 1:
            raise ValueError(f"Expected one audio file per row, found {len(audio)}")
        audio = audio[0]
    return audio


def _recording_id(audio: dict[str, object] | list[dict[str, object]]) -> str:
    """Extract the five-digit ADVANCE source recording ID from its audio path."""
    audio = _single_audio(audio)
    path = audio.get("path")
    if not isinstance(path, str):
        raise ValueError(f"Expected an audio source path, found {path!r}")
    recording_id = Path(path).stem[:5]
    if len(recording_id) != 5 or not recording_id.isdigit():
        raise ValueError(f"Unexpected ADVANCE audio filename: {path!r}")
    return recording_id


def _make_direction(
    ids: list[str],
    recording_ids: list[str],
    queries: Dataset,
    corpus: Dataset,
) -> dict[str, DatasetDict]:
    """Make query/corpus/qrels configs with all same-recording pairs relevant."""
    corpus_ids_by_recording: dict[str, list[str]] = defaultdict(list)
    for item_id, recording_id in zip(ids, recording_ids, strict=True):
        corpus_ids_by_recording[recording_id].append(item_id)

    qrel_rows = [
        {"query-id": query_id, "corpus-id": corpus_id, "score": 1}
        for query_id, recording_id in zip(ids, recording_ids, strict=True)
        for corpus_id in corpus_ids_by_recording[recording_id]
    ]
    qrels = Dataset.from_list(qrel_rows)
    return {
        "queries": DatasetDict({"test": queries}),
        "corpus": DatasetDict({"test": corpus}),
        "qrels": DatasetDict({"test": qrels}),
    }


def build_retrieval_datasets(ds: Dataset) -> dict[str, dict[str, DatasetDict]]:
    """Return retrieval configs for both directions, grouping qrels by recording."""
    ds = ds.select_columns(["image", "audio"])
    audio_feature = ds.features["audio"]
    audio_feature = (
        Sequence(Audio(decode=False))
        if isinstance(audio_feature, Sequence)
        else Audio(decode=False)
    )
    ds = ds.cast_column("audio", audio_feature)
    audio_items = [_single_audio(audio) for audio in ds["audio"]]
    recording_ids = [_recording_id(audio) for audio in audio_items]
    ds = ds.remove_columns("audio").add_column("audio", audio_items)
    ds = ds.cast_column("audio", Audio(decode=False))
    ids = [f"loc{i}" for i in range(len(ds))]
    ds = ds.add_column("id", ids)

    return {
        "a2i": _make_direction(
            ids,
            recording_ids,
            ds.select_columns(["id", "audio"]),
            ds.select_columns(["id", "image"]),
        ),
        "i2a": _make_direction(
            ids,
            recording_ids,
            ds.select_columns(["id", "image"]),
            ds.select_columns(["id", "audio"]),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/advance_retrieval"))
    parser.add_argument("--a2i-repo-id", default=_REPOS["a2i"])
    parser.add_argument("--i2a-repo-id", default=_REPOS["i2a"])
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    source = load_dataset(_SOURCE, split="train")
    datasets = build_retrieval_datasets(source)
    repo_ids = {"a2i": args.a2i_repo_id, "i2a": args.i2a_repo_id}
    for direction, configs in datasets.items():
        repo_id = repo_ids[direction]
        for config_name, dataset in configs.items():
            if args.push:
                commit = dataset.push_to_hub(repo_id, config_name=config_name)
                print(f"Pushed {repo_id}/{config_name} at revision {commit.oid}")
            else:
                output_path = args.out_dir / direction / config_name
                dataset.save_to_disk(output_path)
                print(f"Saved {direction}/{config_name} to {output_path}")

        query_count = len(configs["queries"]["test"])
        corpus_count = len(configs["corpus"]["test"])
        qrel_count = len(configs["qrels"]["test"])
        print(
            f"{direction.upper()}: {query_count} queries, {corpus_count} corpus items, "
            f"{qrel_count} relevant query-corpus pairs"
        )


if __name__ == "__main__":
    main()
