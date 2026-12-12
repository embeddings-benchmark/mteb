#!/usr/bin/env python3
"""Build the Indic DiarBench within-recording speaker retrieval task for MTEB.

Source is `sarvamai/indic-diarbench` at a pinned revision, a joint diarization and ASR
benchmark covering the scheduled languages of India (Mehendale et al., Interspeech
2026). It ships only a `test` split. Each row is a chunk of about 200 s of a recording
session with human-corrected, time-aligned, speaker-attributed turns, and speaker labels
are stable across the chunks of one session. Identity is the session and speaker
together, since labels are numbered per session.

The task is within-recording speaker retrieval: each query is ranked only against the
clips of its own recording (`top_ranked`), so finding the right recording earns nothing
and the score depends on telling that recording's speakers apart. The same person in
another recording is not marked relevant. The build is shaped so that a model has to
match the voice rather than the channel or the moment:

- Near-field recordings are left out. Their participants joined remotely, each on their
  own microphone, so the channel alone identifies the speaker. Far-field recordings use
  one microphone for the whole session. In-the-wild recordings vary, and some may still
  give speakers different channels.
- A query never sits close in time to its positives. Far-field and in-the-wild
  recordings are a single chunk each, so a speaker's earliest turns are the queries and
  the corpus holds only turns starting at least `_MIN_GAP` seconds after the last of
  them.
- Only recordings with at least `_MIN_SPEAKERS_PER_RECORDING` kept speakers are used,
  so every query is ranked against at least two other voices.
- A turn is a clip of 2 to 15 s, and is dropped when other speakers' annotated speech
  overlapping it adds up to more than `_MAX_OTHER_SPEECH` seconds. Same-speaker turns
  that overlap each other in time are kept once.
- Languages with fewer than `_MIN_IDENTITIES` speakers after this are left out, so no
  subset rests on a handful of voices.

Each subset is published in the standard retrieval layout: `<lang>-queries`,
`<lang>-corpus`, `<lang>-qrels` and `<lang>-top_ranked`.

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
_QUERIES_PER_IDENTITY = 3
_CORPUS_PER_IDENTITY = 9
_MIN_CORPUS = 2
_MIN_GAP = 20.0  # seconds between a query and its nearest positive in one recording
_MAX_IDENTITIES = 60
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


def _usable_turns(rows: list[dict]) -> dict[str, dict[str, list[tuple]]]:
    """identity -> chunk -> [(start, end, row_index)] for clean, non-repeating turns."""
    out: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(rows):
        if row["dataset_type"] in _EXCLUDED_TYPES:
            continue
        turns = row["annotated_transcript"]
        kept: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for turn in sorted(turns, key=lambda t: t["start_time"]):
            start, end, speaker = (
                turn["start_time"],
                turn["end_time"],
                turn["speaker_id"],
            )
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
            identity = f"{row['recording_id']}|{speaker}"
            out[identity][row["sample_id"]].append((start, end, idx))
    return out


def _split_identity(chunks: dict[str, list[tuple]]) -> tuple[list, list] | None:
    """Split one speaker's turns into queries and corpus clips that do not share a moment.

    With several chunks, queries come from the fullest chunk and the corpus from the
    others. A single-chunk recording (every far-field and in-the-wild one) gives its
    earliest turns as queries and only turns starting at least `_MIN_GAP` seconds after
    the last query as corpus, spread evenly over the rest of the recording.
    """
    if len(chunks) == 1:
        turns = next(iter(chunks.values()))
        queries = turns[:_QUERIES_PER_IDENTITY]
        later = [t for t in turns if t[0] >= queries[-1][1] + _MIN_GAP]
        if len(later) < _MIN_CORPUS:
            return None
        step = max(1, len(later) // _CORPUS_PER_IDENTITY)
        return queries, later[::step][:_CORPUS_PER_IDENTITY]
    order = sorted(chunks, key=lambda c: (-len(chunks[c]), c))
    queries = chunks[order[0]][:_QUERIES_PER_IDENTITY]
    rest = [list(chunks[c]) for c in sorted(order[1:])]
    corpus = []
    while len(corpus) < _CORPUS_PER_IDENTITY and any(rest):
        for turns in rest:
            if turns and len(corpus) < _CORPUS_PER_IDENTITY:
                corpus.append(turns.pop(0))
    if len(corpus) < _MIN_CORPUS:
        return None
    return queries, corpus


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

        splits = {}
        for identity, chunks in _usable_turns(meta).items():
            split = _split_identity(chunks)
            if split is not None:
                splits[identity] = split
        # Keep the speakers with the most clips, then only recordings with enough of them.
        ranked = sorted(
            splits,
            key=lambda k: (-(len(splits[k][0]) + len(splits[k][1])), k),
        )[:_MAX_IDENTITIES]
        per_session = defaultdict(list)
        for identity in ranked:
            per_session[identity.split("|")[0]].append(identity)
        keep = sorted(
            i
            for ids in per_session.values()
            if len(ids) >= _MIN_SPEAKERS_PER_RECORDING
            for i in ids
        )
        types = sorted({meta[splits[i][0][0][2]]["dataset_type"] for i in keep})

        if len(keep) < _MIN_IDENTITIES:
            print(f"  {code}: skipped, {len(keep)} speakers", flush=True)
            Path(local).unlink(missing_ok=True)
            continue

        audio_col = table.column("audio")
        queries, corpus, qrels = [], [], []
        by_recording: dict[str, list[str]] = defaultdict(list)
        for identity in keep:
            tag = identity.replace("|", "-")
            q_items, c_items = splits[identity]
            doc_ids = []
            for kind, items, out in (("c", c_items, corpus), ("q", q_items, queries)):
                for n, (start, end, idx) in enumerate(items):
                    raw = audio_col[idx].as_py()["bytes"]
                    row_id = f"{code}-{tag}-{kind}{n}"
                    out.append(
                        {
                            "id": row_id,
                            "audio": {"bytes": _slice(raw, start, end), "path": None},
                        }
                    )
                    if kind == "c":
                        doc_ids.append(row_id)
                        by_recording[identity.split("|")[0]].append(row_id)
            for n in range(len(q_items)):
                for doc_id in doc_ids:
                    qrels.append(
                        {
                            "query-id": f"{code}-{tag}-q{n}",
                            "corpus-id": doc_id,
                            "score": 1,
                        }
                    )

        for rows, part in ((queries, "queries"), (corpus, "corpus")):
            Dataset.from_list(rows).cast_column(
                "audio", Audio(sampling_rate=16000)
            ).to_parquet(str(work / f"{code}-{part}.parquet"))
        Dataset.from_list(qrels).to_parquet(str(work / f"{code}-qrels.parquet"))
        # Each query competes only with the clips of its own recording.
        top_ranked = [
            {"query-id": q["id"], "corpus-ids": by_recording[q["id"].split("-")[1]]}
            for q in queries
        ]
        Dataset.from_list(top_ranked).to_parquet(
            str(work / f"{code}-top_ranked.parquet")
        )

        counts[code] = {
            "speakers": len(keep),
            "sessions": len({i.split("|")[0] for i in keep}),
            "queries": len(queries),
            "corpus": len(corpus),
            "types": types,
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
        "Within-recording speaker retrieval: given a clip of one speaker, rank the clips",
        "of the same recording (`top_ranked`) so that the speaker's other clips come",
        "first. Far-field and in-the-wild recordings only, at least three speakers each.",
        "Queries are a speaker's earliest turns and their positives start at least 20 s",
        "later in the same recording.",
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
        commit_message="Within-recording ranking, recordings with 3+ speakers",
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
