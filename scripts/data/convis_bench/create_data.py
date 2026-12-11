#!/usr/bin/env python3
"""Build the ConViS-Bench video + text to video reranking dataset for MTEB.

ConViS-Bench (https://arxiv.org/abs/2509.19245) holds 610 pairs over 543 short
clips. For every pair, about six people rated on a 1 to 5 scale how similar the
two clips are in five concepts. The source file `ConVIS.jsonl` gives the mean
rating of every concept for every pair.

Section 5.3 of the paper ranks four candidate clips per anchor for 133 anchors.
The authors' code repository lists these sets in
`human_annotations/to_be_ranked.json`, but not the final rankings. This script
uses those sets, and derives the relevant candidates from the released pair
ratings. A query is one anchor clip plus one concept name, its candidates are
the clips of the paper's set, and the relevant ones are the candidates with the
highest mean rating in that concept (all of them on a tie, as in the paper's
metric script, which counts any top ranked candidate as a hit).

Of the 133 sets, 54 have a released rating for all four candidates, and 79 for
three of them. `--sets=full` (the default, the shipped task) keeps the 54 full
sets. `--sets=rated` keeps all 133 sets and drops the unrated candidate.

The default invocation downloads only the annotation files and prints the
construction statistics:

    uv run --no-sync python scripts/data/convis_bench/create_data.py

Packaging needs the 1.3 GB of source clips and `ffmpeg` on the path. It writes
the Hub layout (one folder of parquet files per config and a README) to
`--save-dir`, ready for `huggingface-cli upload`:

    uv run --no-sync python scripts/data/convis_bench/create_data.py \
        --work-dir=/path/with/4GB/free --media --save-dir=/path/to/out

Every run writes `queries.jsonl`, `videos.jsonl` and `summary.json` to `--log-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SOURCE_DATASET = "bliberatori/ConViS-Bench"
SOURCE_REVISION = "8fa5ed88078134095103ac43461922697e8a1079"
ANNOTATION_FILE = "ConVIS.jsonl"
EXPECTED_PAIRS = 610
EXPECTED_VIDEOS = 543
# The candidate sets of section 5.3, from the authors' code repository.
SETS_REPO = "benedettaliberatori/convisbench"
SETS_REVISION = "b8fa4ef6982d550a0d082f59785a434477619279"
SETS_FILE = "human_annotations/to_be_ranked.json"
SETS_SHA256 = "5a725ef0c9c96f36c4450a69b6e6f9294a3f13220f7fcae688066bf7a216298f"
EXPECTED_SETS = 133
SET_SIZE = 4

# Order of actions is left out, as in section 5.3 of the paper: annotators did
# not agree on orderings of it across sets of videos.
CONCEPTS = {
    "MainAction": "main action",
    "MainSubjects": "main subjects",
    "MainObjects": "main objects",
    "Location": "location",
}
ALL_CONCEPTS = (*CONCEPTS, "OrderOfActions")

VIDEO_HEIGHT = 240
VIDEO_CRF = 23
AUDIO_BITRATE = "64k"
SHARD_BYTES = 450 * 1024 * 1024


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


def load_sets(path: Path) -> dict[str, list[str]]:
    """Read and validate the paper's anchors and their four candidates."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SETS_SHA256:
        raise ValueError(f"Unexpected content in {path}")
    sets = {
        video_id(anchor): [video_id(doc) for doc in candidates]
        for anchor, candidates in json.loads(raw).items()
    }
    if len(sets) != EXPECTED_SETS:
        raise ValueError(f"Expected {EXPECTED_SETS} sets, found {len(sets)}")
    for anchor, candidates in sets.items():
        if len(set(candidates)) != SET_SIZE or anchor in candidates:
            raise ValueError(f"Bad candidate set for {anchor}")
    return sets


def build_queries(
    pairs: list[dict[str, Any]], sets: dict[str, list[str]], keep: str
) -> list[dict[str, Any]]:
    """Derive one query per paper anchor and concept from the pair ratings."""
    rating = {
        frozenset((video_id(pair["video1"]), video_id(pair["video2"]))): pair
        for pair in pairs
    }
    queries = []
    for anchor in sorted(sets):
        rated = {
            doc: rating[frozenset((anchor, doc))]
            for doc in sets[anchor]
            if frozenset((anchor, doc)) in rating
        }
        if keep == "full" and len(rated) < SET_SIZE:
            continue
        relevant = {}
        for concept in CONCEPTS:
            best = max(pair[concept] for pair in rated.values())
            relevant[concept] = sorted(
                doc for doc, pair in rated.items() if pair[concept] == best
            )
        # A query where every candidate ties has nothing to rank.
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
                    "paper_candidates": sets[anchor],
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
    pairs: list[dict[str, Any]],
    sets: dict[str, list[str]],
    queries: list[dict[str, Any]],
    keep: str,
) -> dict[str, Any]:
    """Count what was built and what a random ranking would score."""
    rated = {
        frozenset((video_id(pair["video1"]), video_id(pair["video2"])))
        for pair in pairs
    }
    rated_per_set = Counter(
        sum(frozenset((anchor, doc)) in rated for doc in docs)
        for anchor, docs in sets.items()
    )
    chance = [len(query["relevant"]) / len(query["candidates"]) for query in queries]
    contrast = [query for query in queries if query["concept_contrast"]]
    anchors = {query["anchor"] for query in queries}
    return {
        "source_pairs": len(pairs),
        "paper_sets": len(sets),
        "paper_sets_by_rated_candidates": dict(sorted(rated_per_set.items())),
        "sets": keep,
        "anchors": len(anchors),
        "queries": len(queries),
        "queries_per_concept": dict(Counter(query["concept"] for query in queries)),
        "queries_dropped_all_tied": 4 * len(anchors) - len(queries),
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
                "paper-candidate-ids": [query["paper_candidates"] for query in queries],
                "concept_contrast": [query["concept_contrast"] for query in queries],
            },
            features=Features(
                {
                    "query-id": string,
                    "anchor": string,
                    "concept": string,
                    "candidate-ids": Sequence(string),
                    "candidate-scores": Sequence(Value("float64")),
                    "paper-candidate-ids": Sequence(string),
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


SETS_DOC = {
    "full": "Keep the sets where all four candidates have a released rating against the anchor.",
    "rated": "Keep every set and drop the candidates without a released rating against the anchor.",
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
`main subjects`, `main objects` or `location`). The candidates are the clips of
the paper's candidate set for that anchor. A candidate is relevant when people
rated it the most similar to the anchor in that concept.

The relevant candidates are derived from the released pair ratings. The paper's
own rankings are not released, so scores on this dataset are not comparable
with Table 4 of the paper.

## Source and licence

The source repository is published under CC BY-NC 4.0. Its clips are trimmed
from [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo)
(YouTube videos, CC BY 4.0). All ratings come from people (volunteers and paid
Prolific workers, about six per pair, 1 to 5 scale). This repository keeps the
CC BY-NC 4.0 licence. Nothing here is generated.

## Construction

Section 5.3 of the paper evaluates retrieval on 133 anchors with four
candidates each. The sets are listed in `{SETS_FILE}` of the authors' code
repository ([{SETS_REPO}](https://github.com/{SETS_REPO}), commit
`{SETS_REVISION}`). The final rankings of the paper are not released.

1. Read the {summary["source_pairs"]} rated pairs from `ConVIS.jsonl` and the {summary["paper_sets"]} candidate sets. Rated candidates per set: {summary["paper_sets_by_rated_candidates"]}.
2. {SETS_DOC[summary["sets"]]}
3. One query per anchor and concept. Order of actions is left out, as in the paper.
4. A candidate is relevant when its mean rating for the concept is the highest of the set. On an exact tie all tied candidates are relevant, as in the paper's metric script. Queries where every candidate ties are dropped ({summary["queries_dropped_all_tied"]} queries).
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
- `query_metadata`: anchor, concept, the mean rating of every candidate, the paper's four candidates, and `concept_contrast`.
- `pairs`: the source ratings of every pair that involves an anchor, with all five concepts and the free text tags.

## Caveats

- Small: {summary["queries"]} queries over {summary["anchors"]} anchors. The four queries of one anchor share their video and candidates.
- The ratings of the concepts are correlated. `concept_contrast` marks the {summary["concept_contrast_queries"]} queries for which another concept of the same anchor has no relevant clip in common, where the concept name must be used.
- The ground truth is a mean of about six ratings, so close candidates are noisy. The paper had three more annotators validate its rankings, this dataset does not.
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


def save(datasets: dict[str, Any], summary: dict[str, Any], out_dir: Path) -> None:
    """Write the Hub layout: `<config>/test-*.parquet` with the videos embedded, and the card."""
    from datasets import Video
    from datasets.table import embed_table_storage

    for config, dataset in datasets.items():
        target = out_dir / config
        target.mkdir(parents=True, exist_ok=True)
        shards = max(1, -(-dataset.data.nbytes // SHARD_BYTES))
        if "video" in dataset.column_names:
            paths = dataset.cast_column("video", Video(decode=False))["video"]
            sizes = sum(Path(video["path"]).stat().st_size for video in paths)
            shards = max(1, -(-sizes // SHARD_BYTES))
        for index in range(shards):
            shard = dataset.shard(num_shards=shards, index=index, contiguous=True)
            shard = shard.with_format("arrow").map(embed_table_storage, batched=True)
            shard.with_format(None).to_parquet(
                target / f"test-{index:05d}-of-{shards:05d}.parquet"
            )
    (out_dir / "README.md").write_text(dataset_card(summary))


def push(
    datasets: dict[str, Any], summary: dict[str, Any], repo_id: str, revision: str
) -> str:
    """Push every config and the card to a branch of a public dataset repository."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.create_branch(repo_id, branch=revision, repo_type="dataset", exist_ok=True)
    for config, dataset in datasets.items():
        dataset.push_to_hub(
            repo_id,
            config_name=config,
            split="test",
            revision=revision,
            commit_message=f"Add {config}",
        )
    api.upload_file(
        path_or_fileobj=dataset_card(summary).encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        commit_message="Add dataset card",
    )
    return api.dataset_info(repo_id, revision=revision).sha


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
    parser.add_argument(
        "--sets",
        choices=("full", "rated"),
        default="full",
        help="full: the 54 paper sets with four rated candidates. "
        "rated: all 133 paper sets, unrated candidates dropped",
    )
    parser.add_argument(
        "--sets-file",
        type=Path,
        help=f"Local copy of {SETS_FILE}, otherwise downloaded at {SETS_REVISION}",
    )
    parser.add_argument("--save-dir", type=Path, help="Write the Hub layout here")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--repo-id", help="Target Hub dataset")
    parser.add_argument("--revision", default="main", help="Target Hub branch")
    parser.add_argument(
        "--log-dir", type=Path, default=Path("results/convis_bench/create_data")
    )
    args = parser.parse_args()
    if args.push and not (args.repo_id and args.media):
        parser.error("--push requires --repo-id and --media")
    if args.save_dir and not args.media:
        parser.error("--save-dir requires --media")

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
    sets_path = args.sets_file
    if sets_path is None:
        sets_path = args.work_dir / "to_be_ranked.json"
        sets_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            f"https://raw.githubusercontent.com/{SETS_REPO}/{SETS_REVISION}/{SETS_FILE}",
            sets_path,
        )
    annotation_path = source_dir / ANNOTATION_FILE
    pairs = load_pairs(annotation_path)
    sets = load_sets(sets_path)
    queries = build_queries(pairs, sets, args.sets)
    summary = summarize(pairs, sets, queries, args.sets)
    summary |= {
        "source_dataset": SOURCE_DATASET,
        "source_revision": SOURCE_REVISION,
        "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        "sets_source": f"{SETS_REPO}@{SETS_REVISION}/{SETS_FILE}",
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
        if args.save_dir or args.push:
            datasets = as_datasets(queries, pairs, video_dir)
        if args.save_dir:
            save(datasets, summary, args.save_dir)
        if args.push:
            summary["hub_repo"] = args.repo_id
            summary["hub_revision"] = push(
                datasets, summary, args.repo_id, args.revision
            )

    summary["elapsed_seconds"] = round(time.time() - started, 1)
    (args.log_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
