#!/usr/bin/env python3
"""Build the WAXAL multilingual speech-text retrieval tasks for MTEB.

WAXAL is a corpus of image-prompted natural speech in Sub-Saharan African languages.
Most of its languages have no presence in mteb's existing multilingual audio tasks,
which cover mainly European and South/East Asian languages.

Speaker-disjoint sampling. WAXAL's original ASR split shares most speakers between train
and test (92 to 99.8% of test speakers appear in train for 10 languages). The source
also ships `data/ASR_v2/metadata/split_map`, a speaker-disjoint re-split that the paper
reports its baselines on. Only rows in v2 `test` or v2 `validation` are used here; both
are speaker-disjoint from v2 train, and taking both gives each language more speakers.
The ASR files are still organised by the original split, and these rows sit in all three
of them; reading original train would mean scanning hundreds of gigabytes, so rows are
taken from the original `test` and `validation` files. Every speaker kept is therefore
unseen in v2 train.

Cleaning. A row is dropped when its transcript carries annotation markers or stray
brackets (`<skip>`, `[?]`, `m]eɖuna`), when a digit sits inside a word (Fula `6e` typed
for `ɓe`), when the clip is shorter than 1 s or longer than 30 s, or when its characters
per second fall outside a third to three times the language median, which catches
truncated audio with a full transcript and long audio with a stub transcript. Akan
transcripts use look-alike symbols for open vowels in places (`Ↄ`, `ℇ`), which are mapped
to the letters `Ɔ` and `Ɛ`.

Sampling. Up to `_TARGET_PER_LANG` rows per language in an order fixed by a hash of the
id, at most `_MAX_PER_SPEAKER` per speaker, each transcription once. Audio is re-encoded
as 16 kHz Opus.

Licence. WAXAL is mixed: the University of Ghana languages are CC-BY-4.0, while the
Makerere and Digital Umuganda languages are CC-BY-SA-4.0. Share-alike propagates to a
derived set, so the published datasets are CC-BY-SA-4.0.

Each direction is published in the standard retrieval layout, one set of configs per
language: `<lang>-queries`, `<lang>-corpus` and `<lang>-qrels`.

Examples:
  # Sample the per-language evaluation subsets.
  uv run python scripts/data/waxal_retrieval/create_data.py --stage sample

  # Sample and publish.
  uv run python scripts/data/waxal_retrieval/create_data.py --stage all --push
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Dataset
from huggingface_hub import HfApi, hf_hub_download

_SOURCE_REPO = "google/WaxalNLP"
_SOURCE_REV = "5f4d8ca24f2b9d168b2ee545f1febaaff4b40580"
_TARGETS = {
    "a2t": "vnahata/waxal-audio-text-retrieval",
    "t2a": "vnahata/waxal-text-audio-retrieval",
}
_LICENSE = "cc-by-sa-4.0"
_SPLIT = "test"

_TARGET_PER_LANG = 300
_MAX_PER_SPEAKER = 15
_MIN_CHARS = 5
_MIN_CLIPS = 100
_MIN_SECONDS, _MAX_SECONDS = 1.0, 30.0
_CPS_FACTOR = 3.0
_RATE = 16000

_COLS = ["id", "speaker_id", "transcription", "gender", "audio"]
_MARKUP = re.compile(r"[<>\[\]{}]")
_DIGIT_IN_WORD = re.compile(r"(?<=[^\W\d_])\d|\d(?=[^\W\d_])")
_LOOKALIKES = str.maketrans({"Ↄ": "Ɔ", "ↄ": "ɔ", "ℇ": "Ɛ"})


def _clean(text: str | None) -> str | None:
    """Return the normalised transcript, or None when it should not be used."""
    text = unicodedata.normalize("NFC", (text or "").strip()).translate(_LOOKALIKES)
    text = " ".join(text.split())
    if len(text) < _MIN_CHARS or _MARKUP.search(text) or _DIGIT_IN_WORD.search(text):
        return None
    return text


def _to_opus(blob: bytes) -> tuple[bytes, float] | None:
    """Re-encode one recording as 16 kHz mono Opus and return it with its duration."""
    decoded = Dataset.from_dict({"audio": [{"bytes": blob, "path": None}]}).cast_column(
        "audio", Audio(sampling_rate=_RATE)
    )[0]["audio"]
    if isinstance(decoded, dict):
        arr = np.asarray(decoded["array"], dtype="float32")
    else:
        samples = decoded.get_all_samples()
        arr = samples.data.numpy()
        arr = arr.mean(axis=0) if arr.ndim > 1 else arr
    seconds = arr.size / _RATE
    if not _MIN_SECONDS <= seconds <= _MAX_SECONDS:
        return None
    buf = io.BytesIO()
    sf.write(buf, arr.astype("float32"), _RATE, format="OGG", subtype="OPUS")
    return buf.getvalue(), seconds


def _shards(api: HfApi, revision: str) -> dict[str, list[str]]:
    """Map each ASR language to its original test and validation files."""
    info = api.repo_info(_SOURCE_REPO, repo_type="dataset", revision=revision)
    shards: dict[str, list[str]] = defaultdict(list)
    for sibling in info.siblings:
        path = sibling.rfilename
        if path.startswith("data/ASR/") and path.endswith(".parquet"):
            if "-test-" in path or "-validation-" in path:
                shards[path.split("/")[2]].append(path)
    return {k: sorted(v) for k, v in shards.items()}


def _v2_eval_ids(lang: str, revision: str, download: Path) -> set[str]:
    path = hf_hub_download(
        _SOURCE_REPO,
        f"data/ASR_v2/metadata/split_map/{lang}.csv",
        repo_type="dataset",
        revision=revision,
        local_dir=download,
    )
    with open(path, encoding="utf-8") as fh:
        return {
            r["id"]
            for r in csv.DictReader(fh)
            if r["v2_split"] in {"test", "validation"}
        }


def _choose(rows: list[dict]) -> list[dict]:
    """Drop speaking-rate outliers, then pick a speaker-capped, deduplicated sample."""
    median = statistics.median(len(r["text"]) / r["seconds"] for r in rows)
    lo, hi = median / _CPS_FACTOR, median * _CPS_FACTOR
    rows = [r for r in rows if lo <= len(r["text"]) / r["seconds"] <= hi]
    rows.sort(key=lambda r: hashlib.md5(r["source_id"].encode("utf-8")).hexdigest())
    chosen, per_speaker, seen = [], Counter(), set()
    for r in rows:
        if len(chosen) >= _TARGET_PER_LANG:
            break
        key = r["text"].casefold()
        speaker = r["speaker_id"] or "?"
        if key in seen or per_speaker[speaker] >= _MAX_PER_SPEAKER:
            continue
        seen.add(key)
        per_speaker[speaker] += 1
        chosen.append(r)
    return chosen


def stage_sample(work: Path, revision: str) -> dict[str, dict]:
    out = work / "audio_sample"
    out.mkdir(parents=True, exist_ok=True)
    download = work / "_download"
    manifest: dict[str, dict] = {}
    t0 = time.time()

    for lang, shards in sorted(_shards(HfApi(), revision).items()):
        dest = out / f"{lang}.parquet"
        if dest.exists():
            manifest[lang] = json.loads(dest.with_suffix(".json").read_text())
            continue
        wanted = _v2_eval_ids(lang, revision, download)
        candidates = []
        for shard in shards:
            local = hf_hub_download(
                _SOURCE_REPO,
                shard,
                repo_type="dataset",
                revision=revision,
                local_dir=download,
            )
            pf = pq.ParquetFile(local)
            for batch in pf.iter_batches(columns=_COLS, batch_size=64):
                for r in batch.to_pylist():
                    if r["id"] not in wanted:
                        continue
                    text = _clean(r["transcription"])
                    blob = (r["audio"] or {}).get("bytes")
                    if text is None or not blob:
                        continue
                    encoded = _to_opus(blob)
                    if encoded is None:
                        continue
                    candidates.append(
                        {
                            "source_id": r["id"],
                            "audio": encoded[0],
                            "seconds": encoded[1],
                            "text": text,
                            "speaker_id": r["speaker_id"],
                            "gender": r["gender"],
                        }
                    )
            del pf
        shutil.rmtree(download, ignore_errors=True)

        rows = _choose(candidates) if candidates else []
        if len(rows) < _MIN_CLIPS:
            print(f"  {lang}: dropped, only {len(rows)} usable", flush=True)
            continue
        Dataset.from_list(rows).to_parquet(str(dest))
        stats = {
            "clips": len(rows),
            "candidates": len(candidates),
            "speakers": len({r["speaker_id"] for r in rows}),
            "gender": dict(Counter(r["gender"] or "unknown" for r in rows)),
        }
        dest.with_suffix(".json").write_text(json.dumps(stats))
        manifest[lang] = stats
        print(f"  {lang}: {stats} ({time.time() - t0:.0f}s)", flush=True)

    (work / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _card(direction: str, langs: list[str]) -> str:
    lines = ["---", f"license: {_LICENSE}", "language:"]
    lines += [f"  - {lang}" for lang in langs]
    lines += ["tags:", "  - mteb", "configs:"]
    for lang in langs:
        for part in ("queries", "corpus", "qrels"):
            lines += [
                f"  - config_name: {lang}-{part}",
                "    data_files:",
                f"      - split: {_SPLIT}",
                f"        path: {lang}-{part}.parquet",
            ]
    query, doc = ("recording", "transcription")
    if direction == "t2a":
        query, doc = doc, query
    lines += [
        "---",
        "",
        "# WAXAL speech-text retrieval (MTEB)",
        "",
        f"Each query is a {query} and its target is the matching {doc}, in {len(langs)}",
        "Sub-Saharan African languages. Rows come from WAXAL's v2 test and validation",
        f"splits (speaker-disjoint from v2 train), cleaned and capped per speaker. Built from `{_SOURCE_REPO}` at",
        f"`{_SOURCE_REV[:7]}`, {_LICENSE}.",
        "",
        "Built by `scripts/data/waxal_retrieval/create_data.py` in the MTEB repo.",
    ]
    return "\n".join(lines) + "\n"


def stage_push(work: Path) -> None:
    api = HfApi()
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    langs = sorted(manifest)
    for direction, repo in _TARGETS.items():
        folder = work / direction
        folder.mkdir(parents=True, exist_ok=True)
        for lang in langs:
            rows = pq.read_table(work / "audio_sample" / f"{lang}.parquet").to_pylist()
            ids = [f"{lang}-{i:05d}" for i in range(len(rows))]
            audio = Dataset.from_dict(
                {
                    "id": ids,
                    "audio": [{"bytes": r["audio"], "path": None} for r in rows],
                }
            ).cast_column("audio", Audio(sampling_rate=_RATE))
            text = Dataset.from_dict({"id": ids, "text": [r["text"] for r in rows]})
            queries, corpus = (audio, text) if direction == "a2t" else (text, audio)
            queries.to_parquet(str(folder / f"{lang}-queries.parquet"))
            corpus.to_parquet(str(folder / f"{lang}-corpus.parquet"))
            Dataset.from_dict(
                {"query-id": ids, "corpus-id": ids, "score": [1] * len(ids)}
            ).to_parquet(str(folder / f"{lang}-qrels.parquet"))
        (folder / "README.md").write_text(_card(direction, langs), encoding="utf-8")
        api.create_repo(repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo,
            repo_type="dataset",
            delete_patterns=["*.parquet", "**/*.parquet"],
            commit_message="Speaker-disjoint v2 sample, standard retrieval layout",
        )
        print(f"pushed {repo}: {len(langs)} languages", flush=True)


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
