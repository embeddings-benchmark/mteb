"""Build the MMAU-Pro audio+text to text reranking data and optionally push it.

The source archive (data.zip, 47.5 GB) is never downloaded whole. The script
reads the zip central directory with HTTP range requests and then fetches only
the members that pass the selection rule.

Run from the repository root:

    python -m scripts.data.mmau_pro.create_data --work-dir <dir> --log-dir <dir>
    python -m scripts.data.mmau_pro.create_data --work-dir <dir> --log-dir <dir> --push

The defaults build the 60 second subset. The full version has no duration cap,
stores PCM WAV as lossless FLAC and is built and uploaded one shard at a time so
that only one shard of audio is on disk at any moment:

    python -m scripts.data.mmau_pro.create_data --work-dir <dir> --log-dir <dir> \
        --max-duration=none --audio-format=flac --shard-bytes=500000000 --workers=2 \
        --repo-id=<user>/MMAU-Pro-AT2T-Reranking-Full --push --public
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
import unicodedata
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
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

# Categories that are single clip and closed-ended. In `voice_chat` the real
# question is spoken inside the clip and the written question is a generic
# instruction from the source ("Choose the correct option that answers the
# question in the audio ..."), which is used unchanged.
KEPT_CATEGORIES = (
    "sound",
    "music",
    "speech",
    "sound_speech",
    "sound_music",
    "music_speech",
    "sound_music_speech",
    "voice_chat",
)
SPOKEN_QUESTION_CATEGORY = "voice_chat"
# Spatial items are single clip and closed-ended too. They are kept (flagged
# `spatial` in metadata) although the MTEB audio collator averages the channels,
# which removes the left/right cues they ask about. In most of them the answer
# is the only capitalised option, so their options are put in sentence case.
# --exclude-spatial drops them.
SPATIAL_CATEGORY = "spatial_audio"
SPATIAL_REASON = "spatial item, not answerable after the mono downmix used by MTEB"
DROPPED_CATEGORIES = {
    "open": "open-ended item without distractors",
    "instruction following": "instruction-following item without answer options",
    "multi": "multi-audio item",
}
MIN_OPTIONS = 2
MAX_DURATION_SECONDS = 60.0
# Upper edges of the duration buckets used in the logs and the dataset card.
DURATION_BUCKETS = (("at most 60 s", 60.0), ("60 s to 3 min", 180.0))
LONGEST_BUCKET = "over 3 min"
_PLACEHOLDERS = {"", "nan", "null", "n/a", "<na>"}
# The "acoustic trend" items carry this option set and their answer is fixed by
# the question wording ("What trend ..." is always Increase and "If the audio is
# reversed ..." is always Decrease), so they are solvable without audio. They are
# kept, to stay close to the source, and flagged in the metadata config.
_TREND_OPTIONS = {"increase", "decrease", "remain constant", "not enough information"}
REPAIR_EMPTY_OPTION = "empty option removed"
REPAIR_ANSWER = "answer matched after whitespace, Unicode and case normalisation"
_LOCAL_HEADER = struct.Struct("<4s5H3I2H")
_PROBE_BYTES = 64 * 1024

ROW_FIELDS = [
    "source_id",
    "category",
    "length_type",
    "audio_path",
    "num_audio",
    "num_options",
    "kept_options",
    "trend_template",
    "spoken_question",
    "spatial",
    "repair",
    "in_base",
    "decision",
    "reason",
    "duration_seconds",
    "sampling_rate",
    "channels",
    "codec",
    "source_bytes",
    "source_sha256",
    "stored_format",
    "stored_bytes",
]
QUERY_FEATURES = Features(
    {
        "id": Value("string"),
        "text": Value("string"),
        "audio": Audio(),
        "category": Value("string"),
    }
)


def duration_bucket(seconds: float) -> str:
    """Name the duration bucket of a clip."""
    for name, upper in DURATION_BUCKETS:
        if seconds <= upper:
            return name
    return LONGEST_BUCKET


def _norm(text: Any) -> str:
    if text is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def resolve_item(row: dict[str, Any], include_spatial: bool = True) -> dict[str, Any]:
    """Apply the metadata rules to one source row.

    Returns `reason` (why the row is dropped, or None), and for kept rows the
    `options` as (source index, text) pairs, the `gold` source index, whether
    the row is a templated trend item and the `repair` that was needed, if any.
    """
    result: dict[str, Any] = {"reason": None, "options": [], "trend": False}
    repairs = []
    category = row["category"]
    if category in DROPPED_CATEGORIES:
        return result | {"reason": DROPPED_CATEGORIES[category]}
    if category == SPATIAL_CATEGORY and not include_spatial:
        return result | {"reason": SPATIAL_REASON}
    if category not in (*KEPT_CATEGORIES, SPATIAL_CATEGORY):
        return result | {"reason": f"unknown category {category}"}
    if len(row["audio_path"]) != 1:
        return result | {"reason": "multi-audio item"}
    question, answer = row["question"], row["answer"]
    options = list(enumerate(row["choices"] if row["choices"] is not None else []))
    if _norm(question) in _PLACEHOLDERS:
        return result | {"reason": "empty question"}
    if any(not text.strip() for _, text in options):
        # An empty string cannot be the answer, so dropping it loses nothing.
        options = [(index, text) for index, text in options if text.strip()]
        repairs.append(REPAIR_EMPTY_OPTION)
    if len(options) < MIN_OPTIONS:
        return result | {"reason": f"fewer than {MIN_OPTIONS} options"}
    if any(_norm(text) in _PLACEHOLDERS for _, text in options):
        return result | {"reason": "placeholder option"}
    if len({_norm(text) for _, text in options}) != len(options):
        return result | {"reason": "duplicate options"}
    gold = [index for index, text in options if text == answer]
    if not gold:
        # Only a match that is unique after normalisation is accepted.
        gold = [index for index, text in options if _norm(text) == _norm(answer)]
        if len(gold) == 1:
            repairs.append(REPAIR_ANSWER)
    if len(gold) != 1:
        return result | {"reason": "answer is not exactly one of the options"}
    if category == SPATIAL_CATEGORY:
        # The source capitalises the answer and lowercases the distractors in
        # most spatial items; one casing for all options removes that cue.
        options = [(index, _sentence_case(text.strip())) for index, text in options]
    return {
        "reason": None,
        "options": options,
        "gold": gold[0],
        "trend": _TREND_OPTIONS <= {_norm(text) for _, text in options},
        "repair": "; ".join(repairs),
    }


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


def inspect_audio(data: bytes, keep_waveform: bool = False) -> dict[str, Any]:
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
    info = {
        "sampling_rate": int(samples.sample_rate),
        "channels": int(waveform.shape[0]),
        "codec": str(decoder.metadata.codec),
        "duration_seconds": waveform.shape[-1] / samples.sample_rate,
    }
    if keep_waveform:
        info["waveform"] = waveform
    return info


def to_flac(data: bytes, waveform: torch.Tensor, sampling_rate: int) -> bytes:
    """Transcode PCM audio to FLAC and prove that it decodes to the same samples."""
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.wav", Path(tmp) / "out.flac"
        source.write_bytes(data)
        subprocess.run(  # noqa: S603
            [  # noqa: S607
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(source),
                "-map_metadata",
                "-1",
                "-bitexact",
                "-c:a",
                "flac",
                "-compression_level",
                "8",
                str(target),
            ],
            check=True,
            capture_output=True,
        )
        flac = target.read_bytes()
    decoded = AudioDecoder(flac).get_all_samples()
    if int(decoded.sample_rate) != sampling_rate:
        raise ValueError("FLAC sampling rate differs from the source")
    if decoded.data.shape != waveform.shape or not torch.equal(decoded.data, waveform):
        raise ValueError("FLAC does not decode to the source samples")
    return flac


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
        item = resolve_item(row, include_spatial=args.include_spatial)
        reason = item["reason"]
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
                "kept_options": len(item["options"]),
                "trend_template": item["trend"],
                "spoken_question": row["category"] == SPOKEN_QUESTION_CATEGORY,
                "spatial": row["category"] == SPATIAL_CATEGORY,
                "repair": item.get("repair", ""),
                "decision": "drop" if reason else "candidate",
                "reason": reason or "",
                "_row": row,
                "_item": item,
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
    cap = math.inf if args.max_duration is None else args.max_duration
    as_flac = args.audio_format == "flac"

    def _over_cap(record: dict[str, Any]) -> bool:
        # Unparseable headers and compressed formats are fetched and measured.
        estimate = probe.get(record["_row"]["audio_path"][0])
        return estimate is not None and estimate > cap + 1.0

    def _fetch(record: dict[str, Any]) -> None:
        name = record["_row"]["audio_path"][0]
        if _over_cap(record):
            record.update(
                decision="drop",
                reason=f"longer than {cap:g} s",
                duration_seconds=round(probe[name], 3),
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
            info = inspect_audio(data, keep_waveform=as_flac)
        except Exception as error:  # noqa: BLE001
            record.update(decision="drop", reason=f"audio does not decode: {error}")
            local.unlink()
            return
        record.update(
            duration_seconds=round(info["duration_seconds"], 3),
            sampling_rate=info["sampling_rate"],
            channels=info["channels"],
            codec=info["codec"],
            stored_format=local.suffix.lstrip(".").lower(),
            stored_bytes=len(data),
        )
        if info["duration_seconds"] > cap:
            record.update(decision="drop", reason=f"longer than {cap:g} s")
            local.unlink()
            return
        if as_flac and info["codec"].startswith("pcm_"):
            # Lossless only: a clip whose FLAC does not decode to exactly the
            # source samples keeps its source bytes.
            try:
                flac = to_flac(data, info["waveform"], info["sampling_rate"])
            except Exception as error:  # noqa: BLE001
                logger.warning("%s stays in its source format: %s", name, error)
            else:
                local.unlink()
                local = local.with_suffix(".flac")
                local.write_bytes(flac)
                record.update(stored_format="flac", stored_bytes=len(flac))
        record.update(decision="keep", _audio_path=local)

    def _query(record: dict[str, Any], with_audio: bool = True) -> dict[str, Any]:
        row = record["_row"]
        source = record["_audio_path"]
        query = {"id": row["id"], "text": row["question"].strip()}
        if with_audio:
            # Audio bytes are read lazily so the clips are never all in memory.
            query["audio"] = {
                "bytes": source.read_bytes(),
                "path": f"{row['id']}{source.suffix}",
            }
        return {**query, "category": row["category"]}

    shard_files: list[str] = []
    if args.shard_bytes:
        # Streaming build: fetch, verify, write, upload and delete one shard of
        # clips at a time. A finished shard leaves a marker, so a rerun resumes.
        # With --base-log-dir, items kept by an earlier build stay in the query
        # shards that build uploaded and only the other items are fetched.
        # Without --push the shards are written under <work dir>/local_queries
        # and kept; a later run with --push and the same work dir uploads them
        # without fetching their clips again.
        base: dict[str, dict[str, str]] = {}
        if args.base_log_dir:
            with (args.base_log_dir / "rows.csv").open(encoding="utf-8") as file:
                base = {
                    row["source_id"]: row
                    for row in csv.DictReader(file)
                    if row["decision"] == "keep"
                }
            if missing := set(base) - {r["source_id"] for r in candidates}:
                raise ValueError(f"Base items no longer selected: {sorted(missing)}")
        prefix = args.shard_prefix or ("test-added" if base else "test")
        shards: list[list[dict[str, Any]]] = [[]]
        shard_size = 0
        for record in candidates:
            if earlier := base.get(record["source_id"]):
                name = Path(record["_row"]["audio_path"][0])
                stored = earlier.get("stored_format") or name.suffix.lstrip(".")
                record.update(
                    decision="keep",
                    duration_seconds=float(earlier["duration_seconds"]),
                    sampling_rate=int(earlier["sampling_rate"]),
                    channels=int(earlier["channels"]),
                    codec=earlier["codec"],
                    source_bytes=int(earlier["source_bytes"]),
                    source_sha256=earlier["source_sha256"],
                    stored_format=stored.lower(),
                    stored_bytes=int(
                        earlier.get("stored_bytes") or earlier["source_bytes"]
                    ),
                    in_base=True,
                    _audio_path=Path(name.name).with_suffix(f".{stored}"),
                )
                continue
            if _over_cap(record):
                _fetch(record)
                continue
            size = archive.members[record["_row"]["audio_path"][0]].file_size
            if shards[-1] and shard_size + size > args.shard_bytes:
                shards.append([])
                shard_size = 0
            shards[-1].append(record)
            shard_size += size
        api = HfApi() if args.push else None
        on_hub: set[str] = set()
        if api:
            api.create_repo(
                args.repo_id, repo_type="dataset", private=True, exist_ok=True
            )
            on_hub = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
        marker_root = work_dir / f"shards-{prefix}"
        marker_dir = marker_root / ("uploaded" if args.push else "local")
        local_marker_dir = marker_root / "local"
        marker_dir.mkdir(parents=True, exist_ok=True)

        def _upload(path: Path, name: str, index: int) -> None:
            if name in on_hub:
                raise ValueError(
                    f"{name} is already on the Hub; pick another --shard-prefix"
                )
            for attempt in range(5):
                try:
                    api.upload_file(
                        path_or_fileobj=str(path),
                        path_in_repo=name,
                        repo_id=args.repo_id,
                        repo_type="dataset",
                        commit_message=f"Add queries shard {index}",
                    )
                    return
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(30 * (attempt + 1))

        for index, shard in enumerate(shards):
            if not shard:
                continue
            name = f"queries/{prefix}-{index:05d}-of-{len(shards):05d}.parquet"
            shard_files.append(name)
            marker = marker_dir / f"{index:05d}.json"
            local_marker = local_marker_dir / f"{index:05d}.json"
            local_parquet = work_dir / "local_queries" / name
            if api and not marker.exists() and local_marker.exists():
                # Built by an earlier run without --push: upload it as it is.
                _upload(local_parquet, name, index)
                marker.write_text(local_marker.read_text())
            if marker.exists():
                done = json.loads(marker.read_text())
                for record in shard:
                    record.update(done[record["source_id"]])
                continue
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(_fetch, shard))
            shard_kept = [r for r in shard if r["decision"] == "keep"]
            if not shard_kept:
                raise ValueError(f"Shard {index} has no usable clip")
            cache_dir = work_dir / "hf_cache"
            parquet = work_dir / "shard.parquet"
            Dataset.from_generator(
                lambda rows=shard_kept: (_query(record) for record in rows),
                cache_dir=str(cache_dir),
                features=QUERY_FEATURES,
            ).to_parquet(str(parquet), batch_size=8)
            if api:
                _upload(parquet, name, index)
                parquet.unlink()
            else:
                local_parquet.parent.mkdir(parents=True, exist_ok=True)
                parquet.replace(local_parquet)
            shutil.rmtree(cache_dir, ignore_errors=True)
            for record in shard_kept:
                record["_audio_path"].unlink()
                # Only the suffix of the deleted file is needed from here on.
                record["_audio_path"] = Path(record["_audio_path"].name)
            marker.write_text(
                json.dumps(
                    {
                        r["source_id"]: {
                            k: (str(v) if isinstance(v, Path) else v)
                            for k, v in r.items()
                            if k not in ("_row", "_item")
                        }
                        for r in shard
                    }
                )
            )
            logger.info(
                "shard %d of %d %s: %d clips, %.0f MB stored",
                index + 1,
                len(shards),
                "uploaded" if api else f"written to {local_parquet}",
                len(shard_kept),
                sum(r["stored_bytes"] for r in shard_kept) / 1e6,
            )
        for record in candidates:
            if "_audio_path" in record:
                record["_audio_path"] = Path(record["_audio_path"])
    else:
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
        item = record["_item"]
        options = [text for _, text in item["options"]]
        doc_ids = [f"{query_id}_{index}" for index, _ in item["options"]]
        gold = f"{query_id}_{item['gold']}"
        queries.append(record)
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
                "num_options": len(options),
                "trend_template": item["trend"],
                "spoken_question": record["spoken_question"],
                "spatial": record["spatial"],
                "duration_bucket": duration_bucket(record["duration_seconds"]),
                "repair": item["repair"],
            }
        )

    datasets = {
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
    if not args.shard_bytes:
        datasets["queries"] = Dataset.from_generator(
            lambda: (_query(record) for record in queries),
            cache_dir=str(work_dir / "hf_cache"),
            features=QUERY_FEATURES,
        )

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
            "kept_categories": [
                *KEPT_CATEGORIES,
                *([SPATIAL_CATEGORY] if args.include_spatial else []),
            ],
            "include_spatial": args.include_spatial,
            "shard_prefix": args.shard_prefix,
            "min_options": MIN_OPTIONS,
            "max_duration_seconds": args.max_duration,
            "workers": args.workers,
            "shard_bytes": args.shard_bytes,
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
        "kept_by_num_options": dict(
            sorted(Counter(len(r["_item"]["options"]) for r in kept).items())
        ),
        "expected_chance_accuracy": statistics.mean(
            1 / len(r["_item"]["options"]) for r in kept
        ),
        "trend_template_items": sum(r["_item"]["trend"] for r in kept),
        "spoken_question_items": sum(r["spoken_question"] for r in kept),
        "spatial_items": sum(r["spatial"] for r in kept),
        "expected_chance_accuracy_without_trend_items": statistics.mean(
            1 / len(r["_item"]["options"]) for r in kept if not r["_item"]["trend"]
        ),
        "repairs": {
            r["source_id"]: r["_item"]["repair"] for r in kept if r["_item"]["repair"]
        },
        "kept_from_base_build": sum(bool(r.get("in_base")) for r in kept),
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
        "audio_format": args.audio_format,
        "stored_formats": dict(Counter(r["stored_format"] for r in kept)),
        "audio_bytes_stored": sum(r["stored_bytes"] for r in kept),
        "duration_buckets": {
            name: {
                "queries": len(rows),
                "hours": round(sum(r["duration_seconds"] for r in rows) / 3600, 2),
                "stored_bytes": sum(r["stored_bytes"] for r in rows),
                "by_category": dict(Counter(r["category"] for r in rows)),
            }
            for name in [*(name for name, _ in DURATION_BUCKETS), LONGEST_BUCKET]
            for rows in [
                [r for r in kept if duration_bucket(r["duration_seconds"]) == name]
            ]
        },
        "queries_shards": shard_files,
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
    option_counts = sorted(int(count) for count in summary["kept_by_num_options"])
    options_table = ", ".join(
        f"{number} options for {summary['kept_by_num_options'][number]} queries"
        for number in summary["kept_by_num_options"]
    )
    title = "MMAU-Pro AT2T Reranking" + ("" if cap is not None else " Full")
    subset = (
        "a subset of" if cap is not None else "the single-clip multiple-choice part of"
    )
    length_rule = (
        f"is at most {cap:g} seconds long"
        if cap is not None
        else "has any length (there is no duration cap)"
    )
    fetch_step = (
        "Read the WAV header of every remaining clip to estimate its duration, then\n"
        "   fetch only the clips that can pass the duration cap and verify their CRC."
        if cap is not None
        else "Fetch every remaining clip and verify its CRC."
    )
    if summary["audio_format"] == "flac":
        formats = ", ".join(
            f"{count} {name.upper()}"
            for name, count in sorted(summary["stored_formats"].items())
        )
        store_step = (
            "Store PCM WAV clips as FLAC, which is lossless: every FLAC file was\n"
            "   decoded again and compared sample for sample with the decoded source\n"
            "   before upload. Sampling rate, bit depth and channel layout are\n"
            "   unchanged, and other formats keep their source bytes. Stored clips:\n"
            f"   {formats}, {summary['audio_bytes_stored'] / 1e9:.1f} GB in total against\n"
            f"   {summary['audio_bytes_kept'] / 1e9:.1f} GB in the source."
        )
    else:
        store_step = (
            "Store the source audio bytes unchanged (WAV or MP3, original sampling rate\n"
            "   and channel layout)."
        )
    buckets = "\n".join(
        f"| {name} | {bucket['queries']} | {bucket['hours']:.1f} | {bucket['stored_bytes'] / 1e9:.1f} |"
        for name, bucket in summary["duration_buckets"].items()
    )
    bucket_categories = "\n".join(
        f"| {category} | "
        + " | ".join(
            str(bucket["by_category"].get(category, 0))
            for bucket in summary["duration_buckets"].values()
        )
        + " |"
        for category in sorted(summary["kept_by_category"])
    )
    bucket_names = " | ".join(summary["duration_buckets"])
    if summary["parameters"]["include_spatial"]:
        spatial_rule = (
            f"   The {summary['spatial_items']} kept `spatial_audio` items ask about left, right, front\n"
            "   or behind. The MTEB audio collator averages the channels, which removes\n"
            "   these cues, so they are hard to answer from the audio as evaluated. In\n"
            "   most of them the source capitalises only the answer option, so their\n"
            "   options are put in sentence case (first letter upper case). They are\n"
            "   marked with `spatial` in the `metadata` config."
        )
    else:
        spatial_rule = (
            "   `spatial_audio` is dropped as well: its questions ask about left,\n"
            "   right, front or behind, cues that the mono downmix of the MTEB audio\n"
            "   collator removes."
        )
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
pretty_name: {title}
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

# {title}

A multiple-choice reranking view of {subset}
[MMAU-Pro](https://huggingface.co/datasets/{summary["source_repo"]})
([paper](https://arxiv.org/abs/2508.13992)). Each query is one audio clip plus a
written English question. The candidates are the answer options of that item
(between {option_counts[0]} and {option_counts[-1]}, four for most items), and exactly one is correct. The data is laid out for the MTEB retrieval
loader (configs `queries`, `corpus`, `qrels`, `top_ranked`).

## Source and licence

Source: `{summary["source_repo"]}` at revision `{summary["source_revision"]}`
(`test.parquet` and `data.zip`). The source is released under CC BY-NC 4.0 and
this derived subset keeps the same licence. Questions, options and answers are
unchanged apart from stripping surrounding whitespace.

## Selection rule

A source item is kept when all of the following hold.

1. Its category is one of {", ".join(f"`{c}`" for c in summary["parameters"]["kept_categories"])}.
   The categories `open`, `instruction following` and `multi` are dropped
   (open-ended without distractors, no options, several clips per question).
{spatial_rule}
2. It references exactly one audio file.
3. It has at least {summary["parameters"]["min_options"]} options with no duplicates after Unicode and case
   normalisation. All source options are used, whatever their number. An
   empty option is removed first.
4. The answer string equals exactly one option. If it equals none, it is
   matched again after whitespace, Unicode and case normalisation, and the
   item is kept only if that gives exactly one option. {len(summary["repairs"])} kept items needed
   one of these two repairs and carry a note in the `repair` column of the
   `metadata` config.
5. The clip decodes completely, is not silent, and {length_rule}.

## Spoken question items

{summary["spoken_question_items"]} kept items come from the `voice_chat` category. Their real question
is spoken inside the clip and the written question is a generic instruction
from the source, such as "Choose the correct option that answers the question
in the audio from the options given below.", used unchanged. What is asked is
only in the speech of the clip, and they are marked with `spoken_question` in
the `metadata` config.

## Templated trend items

{summary["trend_template_items"]} kept items come from one source template whose options include
Increase, Decrease, Remain constant and Not enough information. Their answer
follows from the question wording alone ("What trend ..." is always Increase,
"If the audio is reversed ..." is always Decrease), so they can be answered
without the audio. They are kept to stay close to the source benchmark and are
marked with `trend_template` in the `metadata` config, so that scores can be
reported with and without them.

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
3. {fetch_step}
4. Decode every fetched clip and apply rule 5 on the decoded duration.
5. {store_step}
6. Write one corpus document per option with id `<query id>_<option index>`,
   one positive qrel per query, and a candidate list ordered by a hash of the
   query and document ids so that list position carries no label signal.

## Statistics

- Queries: {summary["kept"]}
- Corpus documents: {summary["corpus_documents"]}
- Options per query: {options_table}
- Expected chance accuracy (mean of 1 / number of options): {summary["expected_chance_accuracy"]:.3f}, and {summary["expected_chance_accuracy_without_trend_items"]:.3f} without the trend items
- Audio duration in seconds: min {duration["min"]:.2f}, median {duration["median"]:.2f}, mean {duration["mean"]:.2f}, max {duration["max"]:.2f}, total {duration["total"] / 3600:.2f} hours

| Clip duration | Queries | Hours of audio | Stored GB |
|---|---|---|---|
{buckets}

| Category | {bucket_names} |
|---|---|---|---|
{bucket_categories}

The `metadata` config maps each query id to its source audio path, category,
length type, skill labels, duration, duration bucket, number of options, the
`trend_template`, `spoken_question` and `spatial` flags, the repair note and the SHA-256 of the source audio
bytes. Use it to break scores down.
{summary.get("card_extra", "")}
## Citation

```bibtex
@article{{kumar_mmau-pro_2025,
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
    shards = result["summary"]["queries_shards"]
    present = set(api.list_repo_files(repo_id, repo_type="dataset"))
    stale = {f for f in present if f.startswith("queries/")} - set(shards)
    if set(shards) - present or (shards and stale and not args.base_log_dir):
        raise ValueError("Query shards on the Hub do not match this build")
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
    if args.public:
        api.update_repo_settings(repo_id, repo_type="dataset", private=False)
    info = api.dataset_info(repo_id)
    return {"repo_id": repo_id, "revision": info.sha, "private": str(info.private)}


def main() -> None:
    """Build the data, write logs, and push when requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument(
        "--max-duration",
        type=lambda value: None if value.lower() == "none" else float(value),
        default=MAX_DURATION_SECONDS,
        help="Duration cap in seconds, or 'none' for the full version.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument(
        "--audio-format",
        choices=("source", "flac"),
        default="source",
        help="'flac' stores PCM WAV clips as FLAC after a verified lossless round trip.",
    )
    parser.add_argument(
        "--shard-bytes",
        type=int,
        default=0,
        help="Build the queries in shards of about this many source bytes. With "
        "--push each shard is uploaded and deleted before the next one is "
        "fetched; without it the shards are kept under <work dir>/local_queries. "
        "Needs --repo-id.",
    )
    parser.add_argument(
        "--base-log-dir",
        type=Path,
        default=None,
        help="Log directory of an earlier build pushed to the same repository. "
        "Its kept items are not fetched or uploaded again; the other items are "
        "added as extra query shards. Needs --shard-bytes.",
    )
    parser.add_argument(
        "--shard-prefix",
        default=None,
        help="File name prefix of the query shards written by this run. Defaults "
        "to 'test', or 'test-added' with --base-log-dir. Use a prefix that is not "
        "on the Hub yet when extending a dataset a second time.",
    )
    parser.add_argument(
        "--exclude-spatial",
        action="store_true",
        help="Drop the spatial_audio items (kept by default, flagged `spatial` in metadata).",
    )
    parser.add_argument("--push", action="store_true")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the repository public after the push.",
    )
    parser.add_argument(
        "--card-extra",
        type=Path,
        default=None,
        help="Markdown file appended to the dataset card, for example baselines.",
    )
    args = parser.parse_args()
    args.include_spatial = not args.exclude_spatial
    logging.basicConfig(level=logging.INFO)
    if args.shard_bytes and not args.repo_id:
        parser.error("--shard-bytes needs --repo-id")
    if args.base_log_dir and not args.shard_bytes:
        parser.error("--base-log-dir needs --shard-bytes")

    result = build(args)
    summary = result["summary"]
    if args.card_extra:
        summary["card_extra"] = "\n" + args.card_extra.read_text(encoding="utf-8")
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
