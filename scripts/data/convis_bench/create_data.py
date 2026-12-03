#!/usr/bin/env python3
"""Build the ConViS-Bench video + text to video reranking dataset for MTEB.

ConViS-Bench (https://arxiv.org/abs/2509.19245) holds 610 pairs over 543 short
clips. For every pair, about six people rated on a 1 to 5 scale how similar the
two clips are in five concepts. The source file `ConVIS.jsonl` gives the mean
rating of every concept for every pair.

A query is one anchor clip plus one concept name. Its candidates are all the
clips the anchor was rated against, and the relevant ones are the candidates
people rated most similar to the anchor in that concept.

The default invocation downloads only the annotation file and prints the
construction statistics:

    uv run --no-sync python scripts/data/convis_bench/create_data.py

Packaging needs the 1.3 GB of source clips and `ffmpeg` on the path:

    uv run --no-sync python scripts/data/convis_bench/create_data.py \
        --work-dir=/path/with/4GB/free --media --push --repo-id=USER/ConViS-Bench-MTEB

Every run writes `queries.jsonl`, `videos.jsonl` and `summary.json` to `--log-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SOURCE_DATASET = "bliberatori/ConViS-Bench"
SOURCE_REVISION = "8fa5ed88078134095103ac43461922697e8a1079"
ANNOTATION_FILE = "ConVIS.jsonl"
EXPECTED_PAIRS = 610
EXPECTED_VIDEOS = 543

# Order of actions is left out, as in section 5.3 of the paper: annotators did
# not agree on orderings of it across sets of videos.
CONCEPTS = {
    "MainAction": "main action",
    "MainSubjects": "main subjects",
    "MainObjects": "main objects",
    "Location": "location",
}
ALL_CONCEPTS = (*CONCEPTS, "OrderOfActions")
# An anchor needs this many rated partners, so that a query has a real choice.
MIN_CANDIDATES = 3
# Candidates within this distance of the best mean rating count as tied with it.
# One rater moving one step changes a mean of four to eight ratings by 0.125 to
# 0.25, so smaller gaps do not separate two candidates.
TIE_TOLERANCE = 0.25

VIDEO_HEIGHT = 240
VIDEO_CRF = 23
AUDIO_BITRATE = "64k"


def video_id(path: str) -> str:
    """Return the clip id for a source path such as `videos/3863_003.mp4`."""
    return Path(path).stem


def load_pairs(path: Path) -> list[dict[str, Any]]:
    """Read and validate the source pair annotations."""
    pairs = [json.loads(line) for line in path.read_text().splitlines() if line]
    if len(pairs) != EXPECTED_PAIRS:
        raise ValueError(f"Expected {EXPECTED_PAIRS} pairs, found {len(pairs)}")
    seen = set()
    for pair in pairs:
        key = frozenset((video_id(pair["video1"]), video_id(pair["video2"])))
        if len(key) != 2 or key in seen:
            raise ValueError(f"Self pair or repeated pair: {sorted(key)}")
        seen.add(key)
        for concept in ALL_CONCEPTS:
            if not 1.0 <= pair[concept] <= 5.0:
                raise ValueError(f"Score out of range in {sorted(key)}")
    videos = {video_id(pair[side]) for pair in pairs for side in ("video1", "video2")}
    if len(videos) != EXPECTED_VIDEOS:
        raise ValueError(f"Expected {EXPECTED_VIDEOS} videos, found {len(videos)}")
    return pairs


def build_queries(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive one query per anchor and concept from the pair scores."""
    partners: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for pair in pairs:
        first, second = video_id(pair["video1"]), video_id(pair["video2"])
        partners[first][second] = pair
        partners[second][first] = pair

    queries = []
    for anchor in sorted(partners):
        rated = partners[anchor]
        if len(rated) < MIN_CANDIDATES:
            continue
        relevant = {}
        for concept in CONCEPTS:
            best = max(pair[concept] for pair in rated.values())
            relevant[concept] = sorted(
                candidate
                for candidate, pair in rated.items()
                if best - pair[concept] <= TIE_TOLERANCE
            )
        kept = [concept for concept in CONCEPTS if len(relevant[concept]) < len(rated)]
        for concept in kept:
            query_id = f"{anchor}-{concept}"
            # The order of the candidates carries no information about relevance.
            candidates = sorted(
                rated,
                key=lambda doc: hashlib.sha256(
                    f"{query_id}|{doc}".encode()
                ).hexdigest(),
            )
            queries.append(
                {
                    "query_id": query_id,
                    "anchor": anchor,
                    "concept": concept,
                    "text": CONCEPTS[concept],
                    "candidates": candidates,
                    "scores": [round(rated[doc][concept], 4) for doc in candidates],
                    "relevant": relevant[concept],
                    # Another concept of this anchor picks none of the same clips,
                    # so the answer cannot be found without reading the concept.
                    "concept_contrast": any(
                        other != concept
                        and not set(relevant[other]) & set(relevant[concept])
                        for other in kept
                    ),
                }
            )
    return queries


def summarize(
    pairs: list[dict[str, Any]], queries: list[dict[str, Any]]
) -> dict[str, Any]:
    """Count what was built and what a random ranking would score."""
    degree = Counter()
    for pair in pairs:
        degree[video_id(pair["video1"])] += 1
        degree[video_id(pair["video2"])] += 1
    chance = [len(query["relevant"]) / len(query["candidates"]) for query in queries]
    contrast = [query for query in queries if query["concept_contrast"]]
    return {
        "source_pairs": len(pairs),
        "source_videos": len(degree),
        "partners_per_video": dict(sorted(Counter(degree.values()).items())),
        "anchors": len({query["anchor"] for query in queries}),
        "queries": len(queries),
        "queries_per_concept": dict(Counter(query["concept"] for query in queries)),
        "queries_dropped_all_tied": 4
        * sum(count >= MIN_CANDIDATES for count in degree.values())
        - len(queries),
        "corpus_videos": len({doc for query in queries for doc in query["candidates"]}),
        "candidates_per_query": dict(
            sorted(Counter(len(query["candidates"]) for query in queries).items())
        ),
        "relevant_per_query": dict(
            sorted(Counter(len(query["relevant"]) for query in queries).items())
        ),
        "chance_hit_rate_at_1": round(statistics.mean(chance), 5),
        "concept_contrast_queries": len(contrast),
        "concept_contrast_chance_hit_rate_at_1": round(
            statistics.mean(
                len(query["relevant"]) / len(query["candidates"]) for query in contrast
            ),
            5,
        ),
        "min_candidates": MIN_CANDIDATES,
        "tie_tolerance": TIE_TOLERANCE,
    }


def probe(path: Path) -> dict[str, Any]:
    """Return duration, frame size and stream counts of a media file."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    info = json.loads(out)
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    return {
        "duration": round(float(info["format"]["duration"]), 3),
        "width": video[0]["width"],
        "height": video[0]["height"],
        "audio_streams": len(audio),
    }


def encode_video(job: tuple[Path, Path]) -> dict[str, Any]:
    """Re-encode one clip at 240 px height and check that it decodes."""
    from torchcodec.decoders import VideoDecoder

    source, target = job
    if not target.exists():
        partial = target.with_suffix(".partial.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vf",
                f"scale=-2:{VIDEO_HEIGHT}",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                str(VIDEO_CRF),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                AUDIO_BITRATE,
                "-ac",
                "1",
                "-movflags",
                "+faststart",
                "-map_metadata",
                "-1",
                str(partial),
            ],
            check=True,
        )
        partial.rename(target)
    before, after = probe(source), probe(target)
    decoder = VideoDecoder(str(target))
    frames = decoder.metadata.num_frames
    first, last = decoder[0], decoder[frames - 1]
    if first.shape[0] != 3 or last.shape != first.shape:
        raise ValueError(f"Unexpected frame shape in {target}")
    if abs(before["duration"] - after["duration"]) > 0.2:
        raise ValueError(f"Duration changed for {target}")
    return {
        "id": target.stem,
        "source_bytes": source.stat().st_size,
        "bytes": target.stat().st_size,
        "source_duration": before["duration"],
        "duration": after["duration"],
        "source_size": f"{before['width']}x{before['height']}",
        "size": f"{after['width']}x{after['height']}",
        "frames": frames,
        "audio_streams": after["audio_streams"],
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def as_datasets(
    queries: list[dict[str, Any]], pairs: list[dict[str, Any]], video_dir: Path
) -> dict[str, Any]:
    """Return the hub configs: corpus, queries, qrels, top_ranked and two tables."""
    from datasets import Dataset, Features, Sequence, Value, Video

    corpus_ids = sorted({doc for query in queries for doc in query["candidates"]})
    used = {query["anchor"] for query in queries}
    string = Value("string")
    return {
        "corpus": Dataset.from_dict(
            {
                "id": corpus_ids,
                "video": [str(video_dir / f"{doc}.mp4") for doc in corpus_ids],
            },
            features=Features({"id": string, "video": Video()}),
        ),
        "queries": Dataset.from_dict(
            {
                "id": [query["query_id"] for query in queries],
                "text": [query["text"] for query in queries],
                "video": [
                    str(video_dir / f"{query['anchor']}.mp4") for query in queries
                ],
            },
            features=Features({"id": string, "text": string, "video": Video()}),
        ),
        "qrels": Dataset.from_dict(
            {
                "query-id": [q["query_id"] for q in queries for _ in q["relevant"]],
                "corpus-id": [doc for q in queries for doc in q["relevant"]],
                "score": [1 for q in queries for _ in q["relevant"]],
            },
            features=Features(
                {"query-id": string, "corpus-id": string, "score": Value("int64")}
            ),
        ),
        "top_ranked": Dataset.from_dict(
            {
                "query-id": [query["query_id"] for query in queries],
                "corpus-ids": [query["candidates"] for query in queries],
            },
            features=Features({"query-id": string, "corpus-ids": Sequence(string)}),
        ),
        "query_metadata": Dataset.from_dict(
            {
                "query-id": [query["query_id"] for query in queries],
                "anchor": [query["anchor"] for query in queries],
                "concept": [query["concept"] for query in queries],
                "candidate-ids": [query["candidates"] for query in queries],
                "candidate-scores": [query["scores"] for query in queries],
                "concept_contrast": [query["concept_contrast"] for query in queries],
            },
            features=Features(
                {
                    "query-id": string,
                    "anchor": string,
                    "concept": string,
                    "candidate-ids": Sequence(string),
                    "candidate-scores": Sequence(Value("float64")),
                    "concept_contrast": Value("bool"),
                }
            ),
        ),
        "pairs": Dataset.from_list(
            [
                {
                    "video1": video_id(pair["video1"]),
                    "video2": video_id(pair["video2"]),
                    **{concept: pair[concept] for concept in ALL_CONCEPTS},
                    "similarities": pair["similarities"],
                    "differences": pair["differences"],
                }
                for pair in pairs
                if video_id(pair["video1"]) in used or video_id(pair["video2"]) in used
            ]
        ),
    }


def dataset_card(summary: dict[str, Any]) -> str:
    """Return the README of the hub repository."""
    configs = "".join(
        f"- config_name: {name}\n  data_files:\n  - split: test\n"
        f"    path: {name}/test-*\n"
        for name in (
            "corpus",
            "queries",
            "qrels",
            "top_ranked",
            "query_metadata",
            "pairs",
        )
    )
    media = summary["media"]
    return f"""---
license: cc-by-nc-4.0
language:
- en
task_categories:
- video-classification
tags:
- mteb
- video
- text
- reranking
pretty_name: ConViS-Bench for MTEB
source_datasets:
- {SOURCE_DATASET}
configs:
{configs}---

# ConViS-Bench for MTEB

Concept conditioned video to video reranking, built from
[ConViS-Bench](https://huggingface.co/datasets/{SOURCE_DATASET}) (revision
`{SOURCE_REVISION}`), the benchmark of the NeurIPS 2025 Datasets and Benchmarks
paper [ConViS-Bench: Estimating Video Similarity Through Semantic Concepts](https://arxiv.org/abs/2509.19245).

A query is an anchor clip plus the name of a concept (`main action`,
`main subjects`, `main objects` or `location`). The candidates are the clips
that people compared with the anchor. A candidate is relevant when people rated
it the most similar to the anchor in that concept.

## Source and licence

The source repository is published under CC BY-NC 4.0. Its clips are trimmed
from [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo)
(YouTube videos, CC BY 4.0). All ratings come from people (volunteers and paid
Prolific workers, about six per pair, 1 to 5 scale). This repository keeps the
CC BY-NC 4.0 licence. Nothing here is generated.

## Construction

The paper evaluates retrieval on 133 anchors with four candidates each and
ground truth rankings from three extra annotators. Those rankings are not
released, so the task is derived again from the released pair scores.

1. Read the {summary["source_pairs"]} rated pairs over {summary["source_videos"]} clips from `ConVIS.jsonl`.
2. An anchor is every clip rated against at least {summary["min_candidates"]} other clips ({summary["anchors"]} clips). Its candidates are all those clips.
3. One query per anchor and concept. Order of actions is left out, as in the paper.
4. A candidate is relevant when its mean rating is within {summary["tie_tolerance"]} of the best candidate of that query. Queries where every candidate is relevant are dropped ({summary["queries_dropped_all_tied"]} queries).
5. The candidate order in `top_ranked` follows a hash of the ids.
6. Clips are re-encoded from 360 px to {VIDEO_HEIGHT} px height (H.264, CRF {VIDEO_CRF}, original frame rate and length, AAC mono audio at {AUDIO_BITRATE}). Every file was decoded with `torchcodec` after encoding.

| | |
|---|---|
| Queries | {summary["queries"]} |
| Anchors | {summary["anchors"]} |
| Corpus clips | {summary["corpus_videos"]} |
| Candidates per query | {summary["candidates_per_query"]} |
| Relevant per query | {summary["relevant_per_query"]} |
| Hit rate at 1 of a random ranking | {summary["chance_hit_rate_at_1"]} |
| Clip length in seconds (mean, min, max) | {media["duration_mean"]}, {media["duration_min"]}, {media["duration_max"]} |

## Configs

- `corpus`: `id`, `video`.
- `queries`: `id` (`<anchor>-<concept>`), `text` (the concept name), `video` (the anchor clip).
- `qrels`: the relevant candidates, score 1.
- `top_ranked`: the candidates of every query.
- `query_metadata`: anchor, concept, the mean rating of every candidate, and `concept_contrast`.
- `pairs`: the source ratings of every pair that involves an anchor, with all five concepts and the free text tags.

## Caveats

- Small: {summary["queries"]} queries over {summary["anchors"]} anchors. The four queries of one anchor share their video and candidates.
- The ratings of the concepts are correlated. A ranking by the mean rating over the four concepts, which ignores the concept name, already puts a relevant clip first for most queries. `concept_contrast` marks the {summary["concept_contrast_queries"]} queries for which another concept of the same anchor has no relevant clip in common, where the concept name must be used.
- The ground truth is a mean of about six ratings, so close candidates are noisy.
- The relevance is relative. The best candidate of a query may still be rated as not very similar.
- The clips keep their audio track. The concepts are visual and the task is scored on the video.

## Citation

```bibtex
@inproceedings{{liberatori2025convisbench,
  author = {{Liberatori, Benedetta and Conti, Alessandro and Vaquero, Lorenzo and Wang, Yiming and Ricci, Elisa and Rota, Paolo}},
  booktitle = {{Advances in Neural Information Processing Systems}},
  title = {{ConViS-Bench: Estimating Video Similarity Through Semantic Concepts}},
  year = {{2025}},
}}
```
"""


def push(datasets: dict[str, Any], summary: dict[str, Any], repo_id: str) -> str:
    """Push every config and the card to a public dataset repository."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
    for config, dataset in datasets.items():
        dataset.push_to_hub(
            repo_id, config_name=config, split="test", commit_message=f"Add {config}"
        )
    api.upload_file(
        path_or_fileobj=dataset_card(summary).encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add dataset card",
    )
    return api.dataset_info(repo_id).sha


def main() -> None:
    """Build, log, and optionally package and push the dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/convis-bench-mteb"))
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Existing copy of the source repository (ConVIS.jsonl and videos/)",
    )
    parser.add_argument("--media", action="store_true", help="Re-encode the clips")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--repo-id", help="Target Hub dataset")
    parser.add_argument(
        "--log-dir", type=Path, default=Path("results/convis_bench/create_data")
    )
    args = parser.parse_args()
    if args.push and not (args.repo_id and args.media):
        parser.error("--push requires --repo-id and --media")

    started = time.time()
    source_dir = args.source_dir
    if source_dir is None:
        from huggingface_hub import snapshot_download

        source_dir = Path(
            snapshot_download(
                SOURCE_DATASET,
                repo_type="dataset",
                revision=SOURCE_REVISION,
                local_dir=args.work_dir / "source",
                allow_patterns=None if args.media else [ANNOTATION_FILE],
            )
        )
    annotation_path = source_dir / ANNOTATION_FILE
    pairs = load_pairs(annotation_path)
    queries = build_queries(pairs)
    summary = summarize(pairs, queries)
    summary |= {
        "source_dataset": SOURCE_DATASET,
        "source_revision": SOURCE_REVISION,
        "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        "parameters": {key: str(value) for key, value in vars(args).items()},
    }

    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / "queries.jsonl").open("w") as handle:
        for query in queries:
            handle.write(json.dumps(query) + "\n")

    if args.media:
        video_dir = args.work_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        needed = sorted(
            {query["anchor"] for query in queries}
            | {doc for query in queries for doc in query["candidates"]}
        )
        jobs = [
            (source_dir / "videos" / f"{name}.mp4", video_dir / f"{name}.mp4")
            for name in needed
        ]
        with ThreadPoolExecutor(args.workers) as pool:
            video_rows = list(pool.map(encode_video, jobs))
        with (args.log_dir / "videos.jsonl").open("w") as handle:
            for row in video_rows:
                handle.write(json.dumps(row) + "\n")
        durations = [row["duration"] for row in video_rows]
        summary["media"] = {
            "videos": len(video_rows),
            "source_bytes": sum(row["source_bytes"] for row in video_rows),
            "bytes": sum(row["bytes"] for row in video_rows),
            "duration_mean": round(statistics.mean(durations), 1),
            "duration_median": round(statistics.median(durations), 1),
            "duration_min": min(durations),
            "duration_max": max(durations),
            "with_audio": sum(row["audio_streams"] > 0 for row in video_rows),
            "frame_sizes": dict(Counter(row["size"] for row in video_rows)),
            "height": VIDEO_HEIGHT,
            "crf": VIDEO_CRF,
        }
        if args.push:
            datasets = as_datasets(queries, pairs, video_dir)
            summary["hub_repo"] = args.repo_id
            summary["hub_revision"] = push(datasets, summary, args.repo_id)

    summary["elapsed_seconds"] = round(time.time() - started, 1)
    (args.log_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
