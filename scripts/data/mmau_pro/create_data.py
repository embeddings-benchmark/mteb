"""Build the MMAU-Pro audio+text to text reranking data and optionally push it.

The source archive (data.zip, 47.5 GB) is never downloaded whole. The script
reads the zip central directory with HTTP range requests and then fetches only
the members that pass the selection rule.

Run from the repository root:

    python -m scripts.data.mmau_pro.create_data --work-dir <dir> --log-dir <dir>
    python -m scripts.data.mmau_pro.create_data --work-dir <dir> --log-dir <dir> --push
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import statistics
import struct
import time
import unicodedata
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Audio, Dataset, Features, Value
from datasets import List as ListFeature
from huggingface_hub import (
    HfApi,
    HfFileSystem,
    get_session,
    hf_hub_download,
    hf_hub_url,
)
from huggingface_hub.utils import build_hf_headers
from torchcodec.decoders import AudioDecoder

logger = logging.getLogger("mmau_pro.create_data")

SOURCE_REPO = "gamma-lab-umd/MMAU-Pro"
SOURCE_REVISION = "b8516c217464d53be36d6dc334fda3cd578ed103"
TARGET_REPO_NAME = "MMAU-Pro-AT2T-Reranking"

# Categories that are single clip, closed-ended and answerable from a mono mix.
KEPT_CATEGORIES = (
    "sound",
    "music",
    "speech",
    "sound_speech",
    "sound_music",
    "music_speech",
    "sound_music_speech",
)
DROPPED_CATEGORIES = {
    "open": "open-ended item without distractors",
    "instruction following": "instruction-following item without answer options",
    "multi": "multi-audio item",
    "voice_chat": "the question itself is spoken inside the audio",
    "spatial_audio": "spatial item, not answerable after the mono downmix used by MTEB",
}
NUM_OPTIONS = 4
MAX_DURATION_SECONDS = 60.0
_PLACEHOLDERS = {"", "nan", "null", "n/a", "<na>"}
# The 180 "acoustic trend" items share this option set and their answer is fixed
# by the question wording ("What trend ..." is always Increase and "If the audio
# is reversed ..." is always Decrease), so they are solvable without audio.
_TREND_OPTIONS = {"increase", "decrease", "remain constant", "not enough information"}
TREND_REASON = "templated trend item, answer fixed by the question wording"
_LOCAL_HEADER = struct.Struct("<4s5H3I2H")
_PROBE_BYTES = 64 * 1024

ROW_FIELDS = [
    "source_id",
    "category",
    "length_type",
    "audio_path",
    "num_audio",
    "num_options",
    "decision",
    "reason",
    "duration_seconds",
    "sampling_rate",
    "channels",
    "codec",
    "source_bytes",
    "source_sha256",
]


def _norm(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def metadata_decision(row: dict[str, Any]) -> str | None:
    """Return the reason a source row is dropped on metadata alone, or None."""
    category = row["category"]
    if category in DROPPED_CATEGORIES:
        return DROPPED_CATEGORIES[category]
    if category not in KEPT_CATEGORIES:
        return f"unknown category {category}"
    if len(row["audio_path"]) != 1:
        return "multi-audio item"
    question, answer = row["question"], row["answer"]
    options = list(row["choices"]) if row["choices"] is not None else []
    if _norm(question) in _PLACEHOLDERS:
        return "empty question"
    if len(options) != NUM_OPTIONS:
        return f"number of options is not {NUM_OPTIONS}"
    if any(_norm(option) in _PLACEHOLDERS for option in options):
        return "empty or placeholder option"
    if len({_norm(option) for option in options}) != len(options):
        return "duplicate options"
    if sum(option == answer for option in options) != 1:
        return "answer is not exactly one of the options"
    if {_norm(option) for option in options} == _TREND_OPTIONS:
        return TREND_REASON
    return None


class RemoteZip:
    """Read members of a zip stored on the Hub with HTTP range requests."""

    def __init__(self, repo: str, revision: str, filename: str) -> None:
        self.url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
        self.session = get_session()
        path = f"datasets/{repo}@{revision}/{filename}"
        with HfFileSystem().open(path, "rb", block_size=8 * 1024 * 1024) as file:
            self.members = {
                info.filename: info for info in zipfile.ZipFile(file).infolist()
            }

    def _read(self, info: zipfile.ZipInfo, num_compressed: int) -> bytes:
        # The local header repeats the name and may carry a different extra field.
        pad = _LOCAL_HEADER.size + len(info.filename.encode()) + 256
        start = info.header_offset
        end = start + pad + num_compressed - 1
        for attempt in range(5):
            try:
                response = self.session.get(
                    self.url,
                    headers={**build_hf_headers(), "Range": f"bytes={start}-{end}"},
                    follow_redirects=True,
                    timeout=120,
                )
                if response.status_code != 206:
                    raise ValueError(f"Range request returned {response.status_code}")
                blob = response.content
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        fields = _LOCAL_HEADER.unpack_from(blob)
        if fields[0] != b"PK\x03\x04":
            raise ValueError(f"Bad local header for {info.filename}")
        data_start = _LOCAL_HEADER.size + fields[9] + fields[10]
        return blob[data_start : data_start + num_compressed]

    def head(self, name: str, num_bytes: int = _PROBE_BYTES) -> bytes:
        """Return the first decompressed bytes of a member."""
        info = self.members[name]
        raw = self._read(info, min(info.compress_size, num_bytes))
        if info.compress_type == zipfile.ZIP_STORED:
            return raw
        return zlib.decompressobj(-15).decompress(raw, num_bytes)

    def read(self, name: str) -> bytes:
        """Return a whole member and verify its CRC."""
        info = self.members[name]
        raw = self._read(info, info.compress_size)
        data = (
            raw
            if info.compress_type == zipfile.ZIP_STORED
            else zlib.decompress(raw, -15)
        )
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError(f"CRC or size mismatch for {name}")
        return data


def wav_duration_from_header(head: bytes, file_size: int) -> float | None:
    """Estimate a WAV duration from its first bytes. Returns None if not parseable."""
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    position, byte_rate = 12, None
    while position + 8 <= len(head):
        chunk_id, chunk_size = struct.unpack_from("<4sI", head, position)
        if chunk_id == b"fmt ":
            byte_rate = struct.unpack_from("<I", head, position + 16)[0]
        elif chunk_id == b"data":
            if not byte_rate:
                return None
            data_bytes = min(chunk_size, file_size - position - 8)
            return data_bytes / byte_rate
        position += 8 + chunk_size + (chunk_size & 1)
    if byte_rate:
        return (file_size - 44) / byte_rate
    return None


def inspect_audio(data: bytes) -> dict[str, Any]:
    """Fully decode a clip and return its properties. Raises if it is unusable."""
    decoder = AudioDecoder(data)
    samples = decoder.get_all_samples()
    waveform = samples.data
    if waveform.shape[-1] == 0:
        raise ValueError("no samples")
    if not bool(waveform.isfinite().all()):
        raise ValueError("non-finite samples")
    if float(waveform.abs().max()) == 0.0:
        raise ValueError("silent clip")
    return {
        "sampling_rate": int(samples.sample_rate),
        "channels": int(waveform.shape[0]),
        "codec": str(decoder.metadata.codec),
        "duration_seconds": waveform.shape[-1] / samples.sample_rate,
    }


def _order_key(query_id: str, doc_id: str) -> bytes:
    return hashlib.sha256(f"{query_id}:{doc_id}".encode()).digest()


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Select, fetch, validate and assemble the reranking data."""
    started = time.time()
    work_dir: Path = args.work_dir
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = hf_hub_download(
        SOURCE_REPO,
        "test.parquet",
        repo_type="dataset",
        revision=SOURCE_REVISION,
        local_dir=work_dir / "source",
    )
    source_rows = pq.read_table(parquet_path).to_pylist()
    archive = RemoteZip(SOURCE_REPO, SOURCE_REVISION, "data.zip")
    logger.info(
        "%d source rows, %d zip members", len(source_rows), len(archive.members)
    )

    records: list[dict[str, Any]] = []
    for row in source_rows:
        reason = metadata_decision(row)
        name = row["audio_path"][0]
        if reason is None and name not in archive.members:
            reason = "audio file missing from data.zip"
        records.append(
            {
                "source_id": row["id"],
                "category": row["category"],
                "length_type": row["length_type"],
                "audio_path": "|".join(row["audio_path"]),
                "num_audio": len(row["audio_path"]),
                "num_options": len(row["choices"]) if row["choices"] is not None else 0,
                "decision": "drop" if reason else "candidate",
                "reason": reason or "",
                "_row": row,
            }
        )
    candidates = [record for record in records if record["decision"] == "candidate"]
    logger.info("%d candidates after the metadata rule", len(candidates))

    # Step 1: estimate durations from WAV headers so long clips are never fetched.
    probe_path = work_dir / "probe.json"
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else {}

    def _probe(record: dict[str, Any]) -> None:
        name = record["_row"]["audio_path"][0]
        if name in probe or not name.lower().endswith(".wav"):
            return
        info = archive.members[name]
        probe[name] = wav_duration_from_header(archive.head(name), info.file_size)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(_probe, candidates))
    probe_path.write_text(json.dumps(probe))

    # Step 2: fetch the clips that can pass the cap and decode every one of them.
    def _fetch(record: dict[str, Any]) -> None:
        name = record["_row"]["audio_path"][0]
        estimate = probe.get(name)
        # Unparseable headers and compressed formats are fetched and measured.
        if estimate is not None and estimate > args.max_duration + 1.0:
            record.update(
                decision="drop",
                reason=f"longer than {args.max_duration:g} s",
                duration_seconds=round(estimate, 3),
            )
            return
        local = audio_dir / name.replace("/", "__")
        if not local.exists():
            data = archive.read(name)
            local.write_bytes(data)
        else:
            data = local.read_bytes()
        record["source_bytes"] = len(data)
        record["source_sha256"] = hashlib.sha256(data).hexdigest()
        try:
            info = inspect_audio(data)
        except Exception as error:  # noqa: BLE001
            record.update(decision="drop", reason=f"audio does not decode: {error}")
            return
        record.update(
            duration_seconds=round(info["duration_seconds"], 3),
            sampling_rate=info["sampling_rate"],
            channels=info["channels"],
            codec=info["codec"],
        )
        if info["duration_seconds"] > args.max_duration:
            record.update(
                decision="drop", reason=f"longer than {args.max_duration:g} s"
            )
            return
        record.update(decision="keep", _audio_path=local)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(_fetch, candidates))

    kept = [record for record in records if record["decision"] == "keep"]
    if len({record["source_id"] for record in kept}) != len(kept):
        raise ValueError("Duplicate source IDs among kept rows")
    hashes = Counter(record["source_sha256"] for record in kept)
    duplicate_audio = sum(count for count in hashes.values() if count > 1)

    # Step 3: assemble queries, corpus, qrels and candidate lists.
    queries, corpus, qrels, top_ranked, metadata = [], [], [], [], []
    for record in kept:
        row = record["_row"]
        query_id = row["id"]
        options = list(row["choices"])
        doc_ids = [f"{query_id}_{index}" for index in range(len(options))]
        gold = doc_ids[options.index(row["answer"])]
        queries.append(
            {
                "id": query_id,
                "text": row["question"].strip(),
                "audio_file": str(record["_audio_path"]),
                "category": row["category"],
            }
        )
        corpus.extend(
            {"id": doc_id, "text": option.strip()}
            for doc_id, option in zip(doc_ids, options, strict=True)
        )
        qrels.append({"query-id": query_id, "corpus-id": gold, "score": 1})
        # Order candidates by a hash so the list position carries no label signal.
        top_ranked.append(
            {
                "query-id": query_id,
                "corpus-ids": sorted(doc_ids, key=lambda d: _order_key(query_id, d)),
            }
        )
        metadata.append(
            {
                "query-id": query_id,
                "source_audio_path": row["audio_path"][0],
                "category": row["category"],
                "length_type": row["length_type"] or "",
                "perceptual_skills": list(row["perceptual_skills"] or []),
                "reasoning_skills": list(row["reasoning_skills"] or []),
                "duration_seconds": record["duration_seconds"],
                "sampling_rate": record["sampling_rate"],
                "channels": record["channels"],
                "source_sha256": record["source_sha256"],
            }
        )

    def _queries() -> Any:
        # Audio bytes are read lazily so the clips are never all held in memory.
        for query in queries:
            source = Path(query["audio_file"])
            yield {
                "id": query["id"],
                "text": query["text"],
                "audio": {
                    "bytes": source.read_bytes(),
                    "path": f"{query['id']}{source.suffix}",
                },
                "category": query["category"],
            }

    datasets = {
        "queries": Dataset.from_generator(
            _queries,
            cache_dir=str(work_dir / "hf_cache"),
            features=Features(
                {
                    "id": Value("string"),
                    "text": Value("string"),
                    "audio": Audio(),
                    "category": Value("string"),
                }
            ),
        ),
        "corpus": Dataset.from_list(corpus),
        "qrels": Dataset.from_list(qrels),
        "top_ranked": Dataset.from_list(
            top_ranked,
            features=Features(
                {
                    "query-id": Value("string"),
                    "corpus-ids": ListFeature(Value("string")),
                }
            ),
        ),
        "metadata": Dataset.from_list(metadata),
    }

    with (args.log_dir / "rows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ROW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    durations = sorted(record["duration_seconds"] for record in kept)
    gold_positions = Counter(
        ranked["corpus-ids"].index(qrel["corpus-id"])
        for ranked, qrel in zip(top_ranked, qrels, strict=True)
    )
    summary = {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "parameters": {
            "kept_categories": KEPT_CATEGORIES,
            "num_options": NUM_OPTIONS,
            "max_duration_seconds": args.max_duration,
            "workers": args.workers,
        },
        "source_rows": len(source_rows),
        "source_rows_by_category": dict(Counter(r["category"] for r in records)),
        "kept": len(kept),
        "kept_by_category": dict(Counter(r["category"] for r in kept)),
        "kept_by_length_type": dict(Counter(str(r["length_type"]) for r in kept)),
        "dropped_by_reason": dict(
            Counter(r["reason"] for r in records if r["decision"] == "drop")
        ),
        "dropped_by_category_and_reason": {
            f"{category} | {reason}": count
            for (category, reason), count in sorted(
                Counter(
                    (r["category"], r["reason"])
                    for r in records
                    if r["decision"] == "drop"
                ).items()
            )
        },
        "corpus_documents": len(corpus),
        "kept_rows_sharing_identical_audio_bytes": duplicate_audio,
        "gold_position_in_candidate_list": dict(sorted(gold_positions.items())),
        "duration_seconds": {
            "min": durations[0],
            "median": statistics.median(durations),
            "mean": statistics.mean(durations),
            "p90": durations[int(0.9 * (len(durations) - 1))],
            "max": durations[-1],
            "total": sum(durations),
        },
        "sampling_rates": dict(Counter(str(r["sampling_rate"]) for r in kept)),
        "channels": dict(Counter(str(r["channels"]) for r in kept)),
        "codecs": dict(Counter(r["codec"] for r in kept)),
        "audio_bytes_kept": sum(r["source_bytes"] for r in kept),
        "build_seconds": round(time.time() - started, 1),
    }
    return {"datasets": datasets, "summary": summary}


def dataset_card(summary: dict[str, Any]) -> str:
    """Render the dataset card from the build summary."""
    categories = "\n".join(
        f"| {category} | {summary['source_rows_by_category'].get(category, 0)} | {count} |"
        for category, count in sorted(summary["kept_by_category"].items())
    )
    dropped = "\n".join(
        f"| {reason} | {count} |"
        for reason, count in sorted(
            summary["dropped_by_reason"].items(), key=lambda item: -item[1]
        )
    )
    duration = summary["duration_seconds"]
    cap = summary["parameters"]["max_duration_seconds"]
    return f"""---
license: cc-by-nc-4.0
language:
- en
task_categories:
- audio-classification
- question-answering
tags:
- audio
- mteb
- reranking
- multiple-choice
pretty_name: MMAU-Pro AT2T Reranking
configs:
- config_name: queries
  data_files:
  - split: test
    path: queries/test-*
- config_name: corpus
  data_files:
  - split: test
    path: corpus/test-*
- config_name: qrels
  data_files:
  - split: test
    path: qrels/test-*
- config_name: top_ranked
  data_files:
  - split: test
    path: top_ranked/test-*
- config_name: metadata
  data_files:
  - split: test
    path: metadata/test-*
---

# MMAU-Pro AT2T Reranking

A multiple-choice reranking view of a subset of
[MMAU-Pro](https://huggingface.co/datasets/{summary["source_repo"]})
([paper](https://arxiv.org/abs/2508.13992)). Each query is one audio clip plus a
written English question. The candidates are the four answer options of that
item, and exactly one is correct. The data is laid out for the MTEB retrieval
loader (configs `queries`, `corpus`, `qrels`, `top_ranked`).

## Source and licence

Source: `{summary["source_repo"]}` at revision `{summary["source_revision"]}`
(`test.parquet` and `data.zip`). The source is released under CC BY-NC 4.0 and
this derived subset keeps the same licence. Questions, options and answers are
unchanged apart from stripping surrounding whitespace.

## Selection rule

A source item is kept when all of the following hold.

1. Its category is one of {", ".join(f"`{c}`" for c in summary["parameters"]["kept_categories"])}.
   The categories `open`, `instruction following`, `multi`, `voice_chat` and
   `spatial_audio` are dropped (open-ended, no options, several clips, spoken
   question, and spatial cues that do not survive a mono downmix).
2. It references exactly one audio file.
3. It has exactly {summary["parameters"]["num_options"]} options, none empty, no duplicates
   after Unicode and case normalisation, and the answer string equals exactly
   one option.
4. Its option set is not the fixed trend template (Increase, Decrease, Remain
   constant, Not enough information). The 180 source items with that option
   set are answered by the question wording alone ("What trend ..." is always
   Increase, "If the audio is reversed ..." is always Decrease).
5. The clip decodes completely, is not silent, and is at most {cap:g} seconds long.

{summary["kept"]} of {summary["source_rows"]} source items are kept.

| Category | Source items | Kept |
|---|---|---|
{categories}

| Reason for dropping | Items |
|---|---|
{dropped}

## Construction

1. Read `test.parquet` and apply rules 1 to 4.
2. Read the central directory of `data.zip` with HTTP range requests. The
   archive is never downloaded whole.
3. Read the WAV header of every remaining clip to estimate its duration, then
   fetch only the clips that can pass the duration cap and verify their CRC.
4. Decode every fetched clip and apply rule 5 on the decoded duration.
5. Store the source audio bytes unchanged (WAV or MP3, original sampling rate
   and channel layout).
6. Write one corpus document per option with id `<query id>_<option index>`,
   one positive qrel per query, and a candidate list ordered by a hash of the
   query and document ids so that list position carries no label signal.

## Statistics

- Queries: {summary["kept"]}
- Corpus documents: {summary["corpus_documents"]} ({summary["parameters"]["num_options"]} per query, chance accuracy {1 / summary["parameters"]["num_options"]:.2f})
- Audio duration in seconds: min {duration["min"]:.2f}, median {duration["median"]:.2f}, mean {duration["mean"]:.2f}, max {duration["max"]:.2f}, total {duration["total"] / 3600:.2f} hours

The `metadata` config maps each query id to its source audio path, category,
length type, skill labels, duration and the SHA-256 of the source audio bytes.

## Citation

```bibtex
@article{{kumar2025mmau,
  title={{MMAU-Pro: A Challenging and Comprehensive Benchmark for Holistic Evaluation of Audio General Intelligence}},
  author={{Kumar, Sonal and Sedl{{\\'a}}{{\\v{{c}}}}ek, {{\\v{{S}}}}imon and Lokegaonkar, Vaibhavi and L{{\\'o}}pez, Fernando and Yu, Wenyi and Anand, Nishit and Ryu, Hyeonggon and Chen, Lichang and Pli{{\\v{{c}}}}ka, Maxim and Hlav{{\\'a}}{{\\v{{c}}}}ek, Miroslav and others}},
  journal={{arXiv preprint arXiv:2508.13992}},
  year={{2025}}
}}
```
"""


def push(result: dict[str, Any], args: argparse.Namespace) -> dict[str, str]:
    """Push every config to a private dataset repository and return its revision."""
    api = HfApi()
    repo_id = args.repo_id or f"{api.whoami()['name']}/{TARGET_REPO_NAME}"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    for config, dataset in result["datasets"].items():
        dataset.push_to_hub(
            repo_id,
            config_name=config,
            split="test",
            private=True,
            commit_message=f"Add {config}",
        )
    api.upload_file(
        path_or_fileobj=dataset_card(result["summary"]).encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add dataset card",
    )
    info = api.dataset_info(repo_id)
    return {"repo_id": repo_id, "revision": info.sha, "private": str(info.private)}


def main() -> None:
    """Build the data, write logs, and push when requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--max-duration", type=float, default=MAX_DURATION_SECONDS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    result = build(args)
    summary = result["summary"]
    if args.push:
        summary["hub"] = push(result, args)
    (args.log_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.log_dir / "dataset_card.md").write_text(
        dataset_card(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
