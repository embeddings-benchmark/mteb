#!/usr/bin/env python3
"""Build the Indic DiarBench within-recording speaker retrieval task for MTEB.

Source is `sarvamai/indic-diarbench` at a pinned revision, a joint diarization and ASR
benchmark covering the scheduled languages of India (Mehendale et al., Interspeech
2026). It ships only a `test` split. Each row is a chunk of about 200 s of a recording
session with human-corrected, time-aligned, speaker-attributed turns. Identity is the
recording and speaker together, since labels are numbered per recording.

The task is within-recording speaker retrieval. Every kept clip is a query, and it is
ranked only against the other clips of its own recording (`top_ranked`), so finding the
right recording earns nothing and the score depends on telling that recording's
speakers apart. The same person in another recording is not marked relevant. The build
is shaped so that a model has to match the voice rather than the channel or the moment:

- Near-field recordings are left out. Their participants joined remotely, each on their
  own microphone, so the channel alone identifies the speaker. Far-field recordings use
  one microphone for the whole session. In-the-wild recordings vary, and some may still
  give speakers different channels.
- A query's candidates exclude every clip, of any speaker, within `_MIN_GAP` seconds of
  it, so neither its positives nor its distractors share its moment.
- Only recordings with at least `_MIN_SPEAKERS_PER_RECORDING` kept speakers are used,
  and a query is kept only if it has a positive and at least two other voices among its
  candidates.
- A turn is a clip of 2 to 15 s, and is dropped when other speakers' annotated speech
  overlapping it adds up to more than `_MAX_OTHER_SPEECH` seconds. Same-speaker turns
  that overlap each other in time are kept once. Each speaker keeps at most
  `_CLIPS_PER_IDENTITY` clips, spread evenly over the recording, so talkative speakers
  do not dominate.
- Languages with fewer than `_MIN_IDENTITIES` speakers after this are left out.

Each subset is published in the standard retrieval layout: `<lang>-queries`,
`<lang>-corpus`, `<lang>-qrels` and `<lang>-top_ranked`. Queries and corpus hold the
same clips; a clip is never its own candidate.

Examples:
  # Build the reshaped tables locally.
  uv run python scripts/data/indic_diarbench_speaker/create_data.py --stage build

  # Build and publish.
  uv run python scripts/data/indic_diarbench_speaker/create_data.py --stage all --push
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Dataset
from huggingface_hub import HfApi, hf_hub_download

_SOURCE_REPO = "sarvamai/indic-diarbench"
_SOURCE_REV = "92877bad8aab6e598167d91c6ee02aa8ca6ede09"
_TARGET = "vnahata/IndicDiarBench-speaker-retrieval"
_LICENSE = "cc-by-4.0"
_SPLIT = "test"

# source config name -> published subset name
_LANGS = {
    "Assamese": "asm",
    "Bengali": "ben",
    "Bodo": "brx",
    "Dogri": "doi",
    "Gujarati": "guj",
    "Hindi": "hin",
    "Kannada": "kan",
    "Kashmiri": "kas",
    "Konkani": "kok",
    "Maithili": "mai",
    "Malayalam": "mal",
    "Manipuri": "mni",
    "Marathi": "mar",
    "Nepali": "npi",
    "Odia": "ory",
    "Punjabi": "pan",
    "Sanskrit": "san",
    "Santali": "sat",
    "Sindhi": "snd",
    "Tamil": "tam",
    "Telugu": "tel",
    "Urdu": "urd",
}

_EXCLUDED_TYPES = {"Near field"}
_MIN_DUR, _MAX_DUR = 2.0, 15.0
_MAX_OTHER_SPEECH = 0.25  # seconds of other speakers' speech allowed inside a clip
_CLIPS_PER_IDENTITY = 12
_MIN_CLIPS = 3
_MIN_GAP = 20.0  # seconds; candidates closer than this to the query are excluded
_MIN_IDENTITIES = 10
_MIN_SPEAKERS_PER_RECORDING = 3


def _other_speech(start: float, end: float, others: list[tuple[float, float]]) -> float:
    """Seconds of [start, end] covered by the union of other speakers' turns."""
    spans = sorted(
        (max(s, start), min(e, end)) for s, e in others if s < end and e > start
    )
    total, cur_s, cur_e = 0.0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _usable_turns(rows: list[dict]) -> dict[str, list[tuple]]:
    """identity -> [(chunk, start, end, row_index)] for clean, non-repeating turns."""
    out: dict[str, list[tuple]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row["dataset_type"] in _EXCLUDED_TYPES:
            continue
        turns = row["annotated_transcript"]
        kept: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for turn in sorted(turns, key=lambda t: t["start_time"]):
            start, end = turn["start_time"], turn["end_time"]
            speaker = turn["speaker_id"]
            if not _MIN_DUR <= end - start <= _MAX_DUR:
                continue
            others = [
                (t["start_time"], t["end_time"])
                for t in turns
                if t["speaker_id"] != speaker
            ]
            if _other_speech(start, end, others) > _MAX_OTHER_SPEECH:
                continue
            if any(s < end and e > start for s, e in kept[speaker]):
                continue
            kept[speaker].append((start, end))
            out[f"{row['recording_id']}|{speaker}"].append(
                (row["sample_id"], start, end, idx)
            )
    return out


def _spread(clips: list[tuple], k: int) -> list[tuple]:
    """At most k clips, evenly spaced over the speaker's turns."""
    if len(clips) <= k:
        return clips
    return [clips[round(i * (len(clips) - 1) / (k - 1))] for i in range(k)]


def _far(a: tuple, b: tuple) -> bool:
    """Whether two clips are at least _MIN_GAP seconds apart (different chunks are)."""
    if a[0] != b[0]:
        return True
    return b[1] >= a[2] + _MIN_GAP or b[2] <= a[1] - _MIN_GAP


def _slice(audio_bytes: bytes, start: float, end: float) -> bytes:
    data, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    clip = data[int(start * rate) : int(end * rate)]
    buf = io.BytesIO()
    sf.write(buf, clip, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def stage_build(work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict] = {}

    for name, code in _LANGS.items():
        if (work / f"{code}-qrels.parquet").exists():
            counts[code] = json.loads((work / f"{code}.json").read_text())
            continue

        local = hf_hub_download(
            _SOURCE_REPO,
            f"{name}/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=_SOURCE_REV,
        )
        table = pq.read_table(local)
        meta = table.drop(["audio"]).to_pylist()

        clips = {
            k: _spread(v, _CLIPS_PER_IDENTITY)
            for k, v in _usable_turns(meta).items()
            if len(v) >= _MIN_CLIPS
        }
        per_recording = defaultdict(list)
        for identity in clips:
            per_recording[identity.split("|")[0]].append(identity)
        recordings = {
            r: ids
            for r, ids in per_recording.items()
            if len(ids) >= _MIN_SPEAKERS_PER_RECORDING
        }

        # Every clip is a query; its candidates are the recording's clips far enough away.
        items = []  # (clip_id, identity, clip)
        for rec, ids in sorted(recordings.items()):
            for identity in sorted(ids):
                for n, clip in enumerate(clips[identity]):
                    tag = identity.replace("|", "-")
                    items.append((f"{code}-{tag}-{n}", identity, clip))
        by_rec = defaultdict(list)
        for item in items:
            by_rec[item[1].split("|")[0]].append(item)

        top_ranked, qrels, used = [], [], set()
        for clip_id, identity, clip in items:
            cands = [
                c
                for c in by_rec[identity.split("|")[0]]
                if c[0] != clip_id and _far(clip, c[2])
            ]
            positives = [c[0] for c in cands if c[1] == identity]
            others = {c[1] for c in cands if c[1] != identity}
            if not positives or len(others) < 2:
                continue
            top_ranked.append(
                {"query-id": f"q-{clip_id}", "corpus-ids": [c[0] for c in cands]}
            )
            qrels += [
                {"query-id": f"q-{clip_id}", "corpus-id": p, "score": 1}
                for p in positives
            ]
            used.add(clip_id)
            used.update(c[0] for c in cands)

        speakers = {
            identity
            for clip_id, identity, _ in items
            if f"q-{clip_id}" in {t["query-id"] for t in top_ranked}
        }
        if len(speakers) < _MIN_IDENTITIES:
            print(f"  {code}: skipped, {len(speakers)} speakers", flush=True)
            Path(local).unlink(missing_ok=True)
            continue

        audio_col = table.column("audio")
        query_ids = {t["query-id"] for t in top_ranked}
        corpus, queries = [], []
        for clip_id, identity, (chunk, start, end, idx) in items:
            if clip_id not in used:
                continue
            blob = {
                "bytes": _slice(audio_col[idx].as_py()["bytes"], start, end),
                "path": None,
            }
            corpus.append({"id": clip_id, "audio": blob})
            if f"q-{clip_id}" in query_ids:
                queries.append({"id": f"q-{clip_id}", "audio": blob})

        for rows, part in ((queries, "queries"), (corpus, "corpus")):
            Dataset.from_list(rows).cast_column(
                "audio", Audio(sampling_rate=16000)
            ).to_parquet(str(work / f"{code}-{part}.parquet"))
        Dataset.from_list(qrels).to_parquet(str(work / f"{code}-qrels.parquet"))
        Dataset.from_list(top_ranked).to_parquet(
            str(work / f"{code}-top_ranked.parquet")
        )

        counts[code] = {
            "speakers": len(speakers),
            "recordings": len({s.split("|")[0] for s in speakers}),
            "queries": len(queries),
            "corpus": len(corpus),
            "types": sorted({meta[clips[s][0][3]]["dataset_type"] for s in speakers}),
        }
        (work / f"{code}.json").write_text(json.dumps(counts[code]))
        print(f"  {code}: {counts[code]}", flush=True)
        Path(local).unlink(missing_ok=True)

    (work / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("built", json.dumps(counts))
    return counts


def _card(codes: list[str]) -> str:
    lines = [
        "---",
        f"license: {_LICENSE}",
        "language:",
        *[f"  - {c}" for c in codes],
        "tags:",
        "  - mteb",
        "configs:",
    ]
    for c in codes:
        for part in ("queries", "corpus", "qrels", "top_ranked"):
            lines += [
                f"  - config_name: {c}-{part}",
                "    data_files:",
                f"      - split: {_SPLIT}",
                f"        path: {c}-{part}.parquet",
            ]
    lines += [
        "---",
        "",
        "# Indic DiarBench speaker retrieval (MTEB)",
        "",
        "Within-recording speaker retrieval: every clip is a query, ranked against the",
        "other clips of its own recording (`top_ranked`), so that the same speaker's",
        "clips come first. Clips within 20 s of the query are excluded. Far-field and",
        "in-the-wild recordings only, at least three speakers each.",
        "",
        f"Source: `{_SOURCE_REPO}` at revision `{_SOURCE_REV[:7]}`, {_LICENSE}, official",
        "`test` split.",
        "",
        "Built by `scripts/data/indic_diarbench_speaker/create_data.py` in the MTEB repo.",
    ]
    return "\n".join(lines) + "\n"


def stage_push(work: Path) -> None:
    api = HfApi()
    codes = sorted(p.name.split("-")[0] for p in work.glob("*-qrels.parquet"))
    (work / "README.md").write_text(_card(codes), encoding="utf-8")
    api.create_repo(_TARGET, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(work),
        repo_id=_TARGET,
        repo_type="dataset",
        allow_patterns=["*.parquet", "README.md"],
        delete_patterns=["*.parquet"],
        commit_message="Every clip a query, time-window exclusion",
    )
    print(f"pushed {_TARGET}: {len(codes)} languages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["build", "push", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("indic_diar_work"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    print(f"source: {_SOURCE_REPO}@{_SOURCE_REV[:7]} (license {_LICENSE})")
    if args.stage in ("build", "all"):
        stage_build(args.work_dir)
    if args.stage == "push" or (args.push and args.stage == "all"):
        stage_push(args.work_dir)


if __name__ == "__main__":
    main()
