#!/usr/bin/env python3
"""Build EPICKitchensActionVA2VARetrieval (video with sound -> video with sound, same EPIC-KITCHENS-100 action).

Steps:
  1. select action clips from the EPIC-KITCHENS-100 train annotations (extension videos only);
  2. download the selected clips from the lightly-ai/epic-kitchens-100-clips mirror (pinned revision);
  3. re-encode: H.264 video without audio track + 16 kHz mono WAV; then a stream-copy remux that drops the GoPro
     timecode track and all container metadata;
  4. write queries / corpus / qrels / metadata parquet shards in the mteb retrieval format.

Inputs:
  --annotations  a clone of https://github.com/epic-kitchens/epic-kitchens-100-annotations
                 (commit ea8b40457a400c3fffa1c7f406ef3dc169cc2522)
  --work-dir     scratch folder for downloaded and re-encoded clips
  --out-dir      output dataset folder (upload it with the dataset card)

Usage:
  python scripts/data/epic_kitchens_action_va2va_retrieval/create_data.py \\
      --annotations epic-kitchens-100-annotations --work-dir work --out-dir EPICKitchensActionVA2VA
  # then: huggingface-cli upload mteb/EPICKitchensActionVA2VARetrieval EPICKitchensActionVA2VA --repo-type dataset
"""

from __future__ import annotations

import argparse
import collections
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Audio, Dataset, Features, Value, Video
from huggingface_hub import hf_hub_download

MIRROR = "lightly-ai/epic-kitchens-100-clips"
MIRROR_REVISION = "a054eacd5f49b9afaaeffe41fe7c583b9c91903a"
# Query participants: a seeded draw of 6 of the participants with at least 1,000 extension actions, so each one
# can give queries for many classes; one third of the 18 participants, leaving two thirds for the corpus.
N_QUERY_PARTICIPANTS, MIN_PARTICIPANT_ACTIONS = 6, 1000
# Per (class, participant) caps, so one kitchen cannot dominate a class.
QUERY_CAP, CORPUS_CAP = 3, 5
# Shorter segments carry little sound or motion; longer ones often contain several actions.
MIN_DUR, MAX_DUR = 1.5, 8.0
# A clip mostly covered by another, differently labelled action would show that action instead.
MAX_OVERLAP = 0.5
# A class needs queries from >= 2 and documents from >= 4 participants, so it is not matched through one kitchen.
MIN_QUERY_PARTICIPANTS, MIN_CORPUS_PARTICIPANTS = 2, 4
SEED = 0
SHARD_ROWS = 400


def _seconds(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def select_clips(annotations: Path) -> list[dict]:
    """Relevance unit is (verb_class, noun_class). Queries come only from the drawn query participants and the
    corpus only from the other participants, so no query shares a kitchen with a corpus clip."""
    a = pd.read_csv(annotations / "EPIC_100_train.csv").assign(epic_split="train")
    # extension videos (P01_101 etc.), the ones in the mirror; all are in the train split
    a = a[a.video_id.str.split("_").str[1].str.len() == 3].copy()
    counts = a.participant_id.value_counts()
    pool = sorted(counts[counts >= MIN_PARTICIPANT_ACTIONS].index)
    query_participants = set(random.Random(SEED).sample(pool, N_QUERY_PARTICIPANTS))
    a["start"] = a.start_timestamp.map(_seconds)
    a["stop"] = a.stop_timestamp.map(_seconds)
    a["dur"] = a.stop - a.start
    a["cls"] = a.verb_class.astype(str) + "_" + a.noun_class.astype(str)
    # share of each clip covered by another action with a different class
    overlap = {}
    for _, d in a.groupby("video_id"):
        s, e, c = d.start.values, d.stop.values, d.cls.values
        for i, nid in enumerate(d.narration_id.values):
            o = np.clip(np.minimum(e[i], e) - np.maximum(s[i], s), 0, None)
            o[c == c[i]] = 0
            overlap[nid] = float(o.max() / (e[i] - s[i] + 1e-9))
    a["ovf"] = a.narration_id.map(overlap)
    a = a[(a.dur >= MIN_DUR) & (a.dur <= MAX_DUR) & (a.ovf <= MAX_OVERLAP)]
    a = a.sort_values(["video_id", "start"])
    ok = [
        c
        for c, d in a.groupby("cls")
        if d[d.participant_id.isin(query_participants)].participant_id.nunique()
        >= MIN_QUERY_PARTICIPANTS
        and d[~d.participant_id.isin(query_participants)].participant_id.nunique()
        >= MIN_CORPUS_PARTICIPANTS
    ]
    classes = list(
        a[a.cls.isin(ok)].groupby("cls").size().sort_values(ascending=False).index
    )
    rng = random.Random(SEED)
    rows = []
    for c in classes:
        d = a[a.cls == c]
        for p, dp in d.groupby("participant_id"):
            cap = QUERY_CAP if p in query_participants else CORPUS_CAP
            by_video = {v: list(x.narration_id) for v, x in dp.groupby("video_id")}
            for v in by_video:
                rng.shuffle(by_video[v])
            picked, videos = [], sorted(by_video)
            # round-robin over the participant's videos
            while len(picked) < cap and any(by_video.values()):
                for v in videos:
                    if by_video[v] and len(picked) < cap:
                        picked.append(by_video[v].pop())
            for nid in picked:
                r = d[d.narration_id == nid].iloc[0]
                rows.append(
                    {
                        "id": nid,
                        "role": "query" if p in query_participants else "corpus",
                        "participant_id": p,
                        "video_id": r.video_id,
                        "start_timestamp": r.start_timestamp,
                        "stop_timestamp": r.stop_timestamp,
                        "duration_s": round(r.dur, 3),
                        "narration": r.narration,
                        "verb": r.verb,
                        "verb_class": int(r.verb_class),
                        "noun": r.noun,
                        "noun_class": int(r.noun_class),
                        "action_class": c,
                        "overlap_other_action": round(r.ovf, 3),
                        "epic_split": r.epic_split,
                        "license": "CC BY-NC 4.0",
                        "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
                        "attribution": "EPIC-KITCHENS-100, University of Bristol (Damen et al. 2022)",
                        "source": f"https://huggingface.co/datasets/{MIRROR}/blob/{MIRROR_REVISION}/clips/{p}/{nid}.mp4",
                    }
                )
    return [r for r in rows if r["role"] == "query"] + [
        r for r in rows if r["role"] == "corpus"
    ]


def fetch(row: dict, work: Path) -> None:
    dst = work / "raw" / row["participant_id"] / f"{row['id']}.mp4"
    done = all(
        (work / "media" / f"{row['id']}.{ext}").exists() for ext in ("mp4", "wav")
    )
    if dst.exists() or done:
        return
    p = hf_hub_download(
        MIRROR,
        f"clips/{row['participant_id']}/{row['id']}.mp4",
        repo_type="dataset",
        revision=MIRROR_REVISION,
        local_dir=work / "download",
    )
    os.replace(p, dst)


def _ffmpeg(ffmpeg: str, *args: object) -> None:
    subprocess.run([ffmpeg, "-v", "error", "-y", *map(str, args)], check=True)


def prepare_media(row: dict, work: Path, ffmpeg: str) -> None:
    src = work / "raw" / row["participant_id"] / f"{row['id']}.mp4"
    video = work / "media" / f"{row['id']}.mp4"
    audio = work / "media" / f"{row['id']}.wav"
    if video.exists() and audio.exists():
        return
    tmp = video.with_suffix(".enc.mp4")
    encode = "-map 0:v:0 -an -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -r 25"
    _ffmpeg(ffmpeg, "-i", src, *encode.split(), "-movflags", "+faststart", tmp)
    # stream copy: drop the GoPro timecode (tmcd) track, all container/stream tags and chapters
    strip = "-map 0:v:0 -c copy -dn -map_metadata -1 -map_chapters -1 -write_tmcd 0"
    _ffmpeg(ffmpeg, "-i", tmp, *strip.split(), "-movflags", "+faststart", video)
    tmp.unlink()
    audio_args = "-map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le"
    _ffmpeg(ffmpeg, "-i", src, *audio_args.split(), audio)


def write_media(out: Path, name: str, rows: list[dict], media: Path) -> None:
    (out / name).mkdir(parents=True, exist_ok=True)
    features = Features(
        {"id": Value("string"), "video": Video(), "audio": Audio(sampling_rate=16000)}
    )
    # small shards keep Arrow offsets under 2 GB
    n = (len(rows) + SHARD_ROWS - 1) // SHARD_ROWS
    for k in range(n):
        part = rows[k * SHARD_ROWS : (k + 1) * SHARD_ROWS]
        data = {"id": [r["id"] for r in part]}
        for col, ext in (("video", "mp4"), ("audio", "wav")):
            data[col] = [
                {
                    "bytes": (media / f"{r['id']}.{ext}").read_bytes(),
                    "path": f"{r['id']}.{ext}",
                }
                for r in part
            ]
        Dataset.from_dict(data, features=features).to_parquet(
            out / name / f"test-{k:05d}-of-{n:05d}.parquet"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = select_clips(args.annotations)
    (args.work_dir / "media").mkdir(parents=True, exist_ok=True)
    for p in {r["participant_id"] for r in rows}:
        (args.work_dir / "raw" / p).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda r: fetch(r, args.work_dir), rows))
        list(ex.map(lambda r: prepare_media(r, args.work_dir, args.ffmpeg), rows))

    queries = [r for r in rows if r["role"] == "query"]
    corpus = [r for r in rows if r["role"] == "corpus"]
    by_class = collections.defaultdict(list)
    for r in corpus:
        by_class[r["action_class"]].append(r["id"])
    qrels = [
        {"query-id": q["id"], "corpus-id": d, "score": 1}
        for q in queries
        for d in by_class[q["action_class"]]
    ]

    out, media = args.out_dir, args.work_dir / "media"
    write_media(out, "queries", queries, media)
    write_media(out, "corpus", corpus, media)
    (out / "qrels").mkdir(parents=True, exist_ok=True)
    qrel_features = Features(
        {
            "query-id": Value("string"),
            "corpus-id": Value("string"),
            "score": Value("int64"),
        }
    )
    Dataset.from_list(qrels, features=qrel_features).to_parquet(
        out / "qrels" / "test-00000-of-00001.parquet"
    )
    (out / "metadata").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).to_parquet(out / "metadata" / "test-00000-of-00001.parquet")
    print(
        f"{len(queries)} queries, {len(corpus)} corpus, {len(qrels)} qrels, {len(by_class)} classes"
    )


if __name__ == "__main__":
    main()
