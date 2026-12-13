"""Build FineCVRVT2VRetrieval from the official FineCVR-1M test split.

Sources (both linked from https://github.com/May2333/FDCA):
- annotations: test.txt and id2vdoname_test.json from the official Google Drive folder
- frames: the official frame archive (Baidu share, finecvr_2.zip.001-.023)

The official test split has 10,043 triplets (reference clip, modification text,
target clip) over 13,046 clips. Nothing is dropped:
- triplets that share (reference clip, stripped text) become one query whose
  targets are all relevant (10,043 triplets -> 10,038 queries);
- every row of test.txt is kept in the ``triplets`` config, which the task uses
  to compute the official per-triplet, reference-excluded recall;
- the corpus is all 13,046 clips of id2vdoname_test.json, the FDCA gallery.

Each clip's officially released frames are packed, in temporal order, into an
MP4 at 2 fps.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import Dataset, DatasetDict, Video

N_TRIPLETS = 10_043
N_QUERIES = 10_038
N_CLIPS = 13_046
FRAMES_PER_CLIP = 8
FPS = 2


def load_triplets(annotations: Path) -> list[dict]:
    rows = []
    with open(annotations / "test.txt", encoding="utf-8") as f:
        for line in f:
            index, ref, target, text, source, class_id = line.rstrip("\n").split("\t")
            rows.append(
                {
                    "index": int(index),
                    "reference-id": ref,
                    "target-id": target,
                    "text": text.strip(),
                    "source": source,
                    "class-id": int(float(class_id)),
                }
            )
    return rows


def build_metadata(rows: list[dict], clip_ids: list[str]):
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:  # dict keeps first-seen order, i.e. official index order
        groups[(row["reference-id"], row["text"])].append(row)

    queries, qrels, triplets = [], [], []
    for members in groups.values():
        query_id = f"q{members[0]['index']:05d}"
        queries.append(
            {
                "id": query_id,
                "text": members[0]["text"],
                "reference-id": members[0]["reference-id"],
            }
        )
        for target in dict.fromkeys(m["target-id"] for m in members):
            qrels.append({"query-id": query_id, "corpus-id": target, "score": 1})
        for m in members:
            triplets.append(
                {
                    "official-index": m["index"],
                    "query-id": query_id,
                    "reference-id": m["reference-id"],
                    "target-id": m["target-id"],
                    "source": m["source"],
                    "class-id": m["class-id"],
                }
            )
    triplets.sort(key=lambda t: t["official-index"])
    return queries, qrels, triplets


def validate(rows, clip_ids, queries, qrels, triplets) -> None:
    clips = set(clip_ids)
    assert len(rows) == N_TRIPLETS, len(rows)
    assert [r["index"] for r in rows] == list(range(N_TRIPLETS))
    assert len(clip_ids) == len(clips) == N_CLIPS
    assert len(queries) == len({q["id"] for q in queries}) == N_QUERIES, len(queries)
    assert len(triplets) == N_TRIPLETS
    assert [t["official-index"] for t in triplets] == list(range(N_TRIPLETS))
    used = {r["reference-id"] for r in rows} | {r["target-id"] for r in rows}
    assert used == clips, (len(used - clips), len(clips - used))
    query_ref = {q["id"]: q["reference-id"] for q in queries}
    assert len({(q["id"], q["reference-id"]) for q in queries}) == N_QUERIES
    for qrel in qrels:
        assert qrel["corpus-id"] in clips
        assert qrel["corpus-id"] != query_ref[qrel["query-id"]]
    assert len({(q["query-id"], q["corpus-id"]) for q in qrels}) == len(qrels)
    assert {q["query-id"] for q in qrels} == set(query_ref)
    for t in triplets:
        assert query_ref[t["query-id"]] == t["reference-id"]


def frame_sort_key(path: Path):
    """Order frames by the last integer in the file name (temporal order)."""
    numbers = re.findall(r"\d+", path.stem)
    return (int(numbers[-1]) if numbers else -1, path.name)


def pack_clip(args: tuple[str, Path, Path]) -> str:
    clip_id, frame_dir, output_path = args
    if output_path.exists() and output_path.stat().st_size > 0:
        return clip_id
    frames = sorted(
        (
            p
            for p in frame_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ),
        key=frame_sort_key,
    )
    if len(frames) != FRAMES_PER_CLIP:
        raise ValueError(
            f"{clip_id}: expected {FRAMES_PER_CLIP} frames, got {len(frames)}"
        )
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        for frame in frames:
            f.write(f"file '{frame.resolve()}'\nduration {1 / FPS}\n")
        f.write(f"file '{frames[-1].resolve()}'\n")
        f.flush()
        tmp = output_path.with_suffix(".tmp.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                f.name,
                "-vf",
                f"fps={FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-frames:v",
                str(FRAMES_PER_CLIP),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(tmp),
            ],
            check=True,
        )
        tmp.rename(output_path)
    return clip_id


def video_path(video_dir: Path, clip_id: str) -> Path:
    return video_dir / f"{clip_id}.mp4"


def pack_all(clip_dirs: dict[str, Path], video_dir: Path, workers: int) -> None:
    video_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(c, d, video_path(video_dir, c)) for c, d in clip_dirs.items()]
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(pack_clip, jobs, chunksize=16), 1):
            if i % 1000 == 0:
                print(f"packed {i}/{len(jobs)}")


def find_clip_dirs(frames_root: Path, clip_ids: list[str]) -> dict[str, Path]:
    """Map every clip id to its frame directory; fail loudly on any gap."""
    wanted = set(clip_ids)
    found: dict[str, list[Path]] = defaultdict(list)
    for d in frames_root.rglob("*"):
        if d.is_dir() and d.name in wanted:
            found[d.name].append(d)
    missing = sorted(wanted - set(found))
    ambiguous = {c: p for c, p in found.items() if len(p) > 1}
    if missing or ambiguous:
        raise SystemExit(
            f"{len(missing)} clips have no frame directory (first: {missing[:5]}); "
            f"{len(ambiguous)} clips have several (first: {list(ambiguous.items())[:2]})"
        )
    return {c: p[0] for c, p in found.items()}


def build_datasets(clip_ids, queries, qrels, triplets, video_dir: Path):
    corpus = Dataset.from_list(
        [{"id": c, "video": str(video_path(video_dir, c))} for c in clip_ids]
    ).cast_column("video", Video())
    query_ds = Dataset.from_list(
        [
            {
                "id": q["id"],
                "text": q["text"],
                "video": str(video_path(video_dir, q["reference-id"])),
            }
            for q in queries
        ]
    ).cast_column("video", Video())
    return {
        "corpus": corpus,
        "queries": query_ds,
        "qrels": Dataset.from_list(qrels),
        "triplets": Dataset.from_list(triplets),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--repo-id", default="myang333/FineCVRVT2VRetrieval")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    rows = load_triplets(args.annotations)
    with open(args.annotations / "id2vdoname_test.json") as f:
        clip_ids = sorted(json.load(f).values())
    queries, qrels, triplets = build_metadata(rows, clip_ids)
    validate(rows, clip_ids, queries, qrels, triplets)
    print(
        f"triplets {len(triplets)}, queries {len(queries)}, qrels {len(qrels)}, corpus {len(clip_ids)}"
    )

    clip_dirs = find_clip_dirs(args.frames_root, clip_ids)
    pack_all(clip_dirs, args.video_dir, args.workers)
    datasets = build_datasets(clip_ids, queries, qrels, triplets, args.video_dir)
    for name, ds in datasets.items():
        print(name, ds)

    if args.push_to_hub:
        for name, ds in datasets.items():
            DatasetDict({"test": ds}).push_to_hub(args.repo_id, name)


if __name__ == "__main__":
    main()
