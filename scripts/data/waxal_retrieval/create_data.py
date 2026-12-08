#!/usr/bin/env python3
"""Build the WAXAL multilingual speech-text retrieval tasks for MTEB.

WAXAL is a corpus of image-prompted natural speech in Sub-Saharan African languages.
Most of its languages have no presence in mteb's existing multilingual audio tasks,
which cover mainly European and South/East Asian languages, so this is a coverage
addition rather than another dataset in an already well-served direction.

Only the official ASR test split is used. It holds about 34,000 utterances averaging about
20 seconds each, so a sample is taken. Each language's test shards are downloaded,
read, and deleted again before the next language. The id, speaker and transcription
columns of every row are read first and rows are picked in an order fixed by a hash of
their id. A speaker contributes at most
`_MAX_PER_SPEAKER` utterances, because WAXAL records long sessions per speaker and some
languages have as few as 18 speakers in test; without the cap a handful of voices would
make up most of a subset. A transcription is kept once, since a repeated one would be
relevant to only one of the recordings sharing it. Audio is then decoded for the chosen
rows only and re-encoded as 16 kHz Opus.

Licence. WAXAL is mixed: the University of Ghana languages are CC-BY-4.0, while the
Makerere and Digital Umuganda languages are CC-BY-SA-4.0. Share-alike propagates to a
derived set, so the published dataset is CC-BY-SA-4.0.

Examples:
  # Sample the per-language evaluation subsets.
  uv run python scripts/data/waxal_retrieval/create_data.py --stage sample

  # Sample and publish.
  uv run python scripts/data/waxal_retrieval/create_data.py --stage all --push
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Dataset
from huggingface_hub import HfApi, hf_hub_download

_SOURCE_REPO = "google/WaxalNLP"
_SOURCE_REV = "5f4d8ca24f2b9d168b2ee545f1febaaff4b40580"
_TARGET_REPO = "vnahata/waxal-audio-text-retrieval"
_LICENSE = "cc-by-sa-4.0"
_SPLIT = "test"

_TARGET_PER_LANG = 300
_MAX_PER_SPEAKER = 15
_MIN_CHARS = 5
_MIN_CLIPS = 100
_RATE = 16000

_META_COLS = ["id", "speaker_id", "transcription", "gender"]


def _test_shards(api: HfApi, revision: str) -> dict[str, list[str]]:
    """Map each ASR language to its test shards."""
    info = api.repo_info(_SOURCE_REPO, repo_type="dataset", revision=revision)
    shards: dict[str, list[str]] = defaultdict(list)
    for sibling in info.siblings:
        path = sibling.rfilename
        if "/ASR/" in path and path.endswith(".parquet") and "-test-" in path:
            shards[path.split("/")[2]].append(path)
    return {k: sorted(v) for k, v in shards.items()}


def _choose(meta: list[dict]) -> list[dict]:
    """Pick a speaker-capped, deduplicated sample in a fixed hash order."""
    order = sorted(meta, key=lambda r: hashlib.md5(r["id"].encode("utf-8")).hexdigest())
    chosen, per_speaker, seen = [], defaultdict(int), set()
    for r in order:
        if len(chosen) >= _TARGET_PER_LANG:
            break
        text = (r["transcription"] or "").strip()
        if len(text) < _MIN_CHARS:
            continue
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        speaker = r["speaker_id"] or "?"
        if per_speaker[speaker] >= _MAX_PER_SPEAKER:
            continue
        seen.add(key)
        per_speaker[speaker] += 1
        chosen.append({**r, "transcription": text})
    return chosen


def _to_opus(blob: bytes) -> bytes | None:
    """Re-encode one recording as 16 kHz mono Opus; WAXAL ships 16 kHz MP3."""
    decoded = Dataset.from_dict({"audio": [{"bytes": blob, "path": None}]}).cast_column(
        "audio", Audio(sampling_rate=_RATE)
    )[0]["audio"]
    if isinstance(decoded, dict):
        arr = np.asarray(decoded["array"], dtype="float32")
    else:
        samples = decoded.get_all_samples()
        arr = samples.data.numpy()
        arr = arr.mean(axis=0) if arr.ndim > 1 else arr
    if arr.size < _RATE // 2:
        return None
    buf = io.BytesIO()
    sf.write(buf, arr.astype("float32"), _RATE, format="OGG", subtype="OPUS")
    return buf.getvalue()


def stage_sample(work: Path, revision: str) -> dict[str, dict]:
    out = work / "audio_sample"
    out.mkdir(parents=True, exist_ok=True)
    download = work / "_download"
    manifest: dict[str, dict] = {}
    t0 = time.time()

    for lang, shards in sorted(_test_shards(HfApi(), revision).items()):
        dest = out / f"{lang}.parquet"
        if dest.exists():
            manifest[lang] = json.loads(dest.with_suffix(".json").read_text())
            continue

        # Metadata first, remembering where each row lives. Reading these files over
        # HTTP costs one request per row, since the source stores one row per row
        # group, so each shard is downloaded instead and removed once the language is done.
        local: dict[str, str] = {}
        meta: list[dict] = []
        for shard in shards:
            local[shard] = hf_hub_download(
                _SOURCE_REPO,
                shard,
                repo_type="dataset",
                revision=revision,
                local_dir=download,
            )
            pf = pq.ParquetFile(local[shard])
            cols = pf.read(columns=_META_COLS).to_pylist()
            starts = np.cumsum(
                [0]
                + [
                    pf.metadata.row_group(g).num_rows
                    for g in range(pf.metadata.num_row_groups)
                ]
            )
            for i, r in enumerate(cols):
                g = int(np.searchsorted(starts, i, side="right") - 1)
                meta.append(
                    {**r, "_shard": shard, "_rg": g, "_off": int(i - starts[g])}
                )
        chosen = _choose(meta)

        # Audio for the chosen rows only.
        by_shard: dict[str, list[dict]] = defaultdict(list)
        for r in chosen:
            by_shard[r["_shard"]].append(r)
        rows = []
        for shard, picks in by_shard.items():
            pf = pq.ParquetFile(local[shard])
            for r in sorted(picks, key=lambda p: (p["_rg"], p["_off"])):
                rec = pf.read_row_group(r["_rg"], columns=["id", "audio"]).slice(
                    r["_off"], 1
                )
                rec = rec.to_pylist()[0]
                if rec["id"] != r["id"] or not (rec["audio"] or {}).get("bytes"):
                    continue
                blob = _to_opus(rec["audio"]["bytes"])
                if blob is None:
                    continue
                rows.append(
                    {
                        "source_id": r["id"],
                        "audio": blob,
                        "text": r["transcription"],
                        "speaker_id": r["speaker_id"],
                        "gender": r["gender"],
                    }
                )
            del pf

        shutil.rmtree(download, ignore_errors=True)
        if len(rows) < _MIN_CLIPS:
            print(f"  {lang}: dropped, only {len(rows)} usable", flush=True)
            continue
        rows.sort(key=lambda r: hashlib.md5(r["source_id"].encode()).hexdigest())
        Dataset.from_list(rows).to_parquet(str(dest))
        stats = {"clips": len(rows), "speakers": len({r["speaker_id"] for r in rows})}
        dest.with_suffix(".json").write_text(json.dumps(stats))
        manifest[lang] = stats
        print(f"  {lang}: {stats} ({time.time() - t0:.0f}s)", flush=True)

    (work / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def stage_push(work: Path) -> None:
    """Publish one config per language with aligned audio and transcription."""
    api = HfApi()
    api.create_repo(_TARGET_REPO, repo_type="dataset", exist_ok=True)
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))

    for lang in sorted(manifest):
        rows = pq.read_table(work / "audio_sample" / f"{lang}.parquet").to_pylist()
        ds = Dataset.from_dict(
            {
                "id": [f"{lang}-{i:05d}" for i in range(len(rows))],
                "audio": [{"bytes": r["audio"], "path": None} for r in rows],
                "text": [r["text"] for r in rows],
                "speaker_id": [r["speaker_id"] for r in rows],
                "gender": [r["gender"] for r in rows],
                "source_id": [r["source_id"] for r in rows],
            }
        ).cast_column("audio", Audio(sampling_rate=_RATE))
        ds.push_to_hub(_TARGET_REPO, config_name=lang, split=_SPLIT)
        print(f"  pushed {lang}: {len(ds)} clips", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["sample", "push", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("waxal_work"))
    parser.add_argument("--source-revision", default=_SOURCE_REV)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"source: {_SOURCE_REPO}@{args.source_revision[:7]} (published as {_LICENSE})"
    )

    if args.stage in ("sample", "all"):
        stage_sample(args.work_dir, args.source_revision)
    if args.stage == "push" or (args.push and args.stage == "all"):
        stage_push(args.work_dir)


if __name__ == "__main__":
    main()
