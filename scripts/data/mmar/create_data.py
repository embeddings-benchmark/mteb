#!/usr/bin/env python3
"""Build the MMAR audio + text to text multiple-choice reranking dataset for MTEB.

MMAR (https://arxiv.org/abs/2505.13032) holds 1,000 audio question answer items
over real internet audio. Each retained item becomes one query (audio clip and
written question) whose candidates are the answer options of that item.

The question, options, and answer of every item come from `MMAR-meta.jsonl` in
the authors' GitHub repository, which carries their corrected answers. The
audio comes from the archive on the Hugging Face Hub. Both are pinned.

The default invocation downloads only the pinned metadata (about 3 MB),
validates it, and prints construction statistics:

    uv run --no-sync python scripts/data/mmar/create_data.py

Validating and packaging the audio needs the 3 GB source archive plus about
3.5 GB for the extracted files:

    uv run --no-sync python scripts/data/mmar/create_data.py \
        --work-dir /path/with/10GB/free --download-audio --save-to-disk

    uv run --no-sync python scripts/data/mmar/create_data.py \
        --work-dir /path/with/10GB/free --download-audio --push \
        --repo-id USER/MMAR-MTEB

Every run writes a per row log (`rows.jsonl`) and a `summary.json` to
`--log-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tarfile
import time
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from datasets import Audio, Dataset, DatasetDict
from huggingface_hub import DatasetCard, HfApi, hf_hub_download
from torchcodec.decoders import AudioDecoder
from torchcodec.encoders import AudioEncoder

# Metadata: the authors' GitHub repository. It corrects five answers of the
# metadata file that ships with the audio on the Hub.
META_REPO = "ddlBoJack/MMAR"
META_COMMIT = "a355584b33638e48462c817a7c001db1c54f6eb2"
META_FILE = "MMAR-meta.jsonl"
META_URL = f"https://raw.githubusercontent.com/{META_REPO}/{META_COMMIT}/{META_FILE}"
META_SHA256 = "1c9a343e7bebf1037482b935c54eacd43cc63df7b2c668724b5560caf1f84fad"
# Audio: the archive on the Hub. Its own metadata file is only read to check
# that both sources describe the same items.
SOURCE_DATASET = "BoJack/MMAR"
SOURCE_REVISION = "3bd051123480e80d273ae9e8e9f1653f49010ac7"
ARCHIVE_META_FILE = "MMAR-meta.json"
AUDIO_ARCHIVE = "mmar-audio.tar.gz"
EXPECTED_SOURCE_ROWS = 1_000
LOSSLESS_PCM_CODECS = {"pcm_s16le", "pcm_s24le"}

REQUIRED_FIELDS = (
    "id",
    "audio_path",
    "question",
    "choices",
    "answer",
    "modality",
    "category",
    "sub-category",
    "language",
    "source",
    "url",
    "timestamp",
)
# The GitHub metadata also holds the audio cue, a grading rubric, and a worked
# solution for every item. All three describe the answer, so they are never
# read and never reach the converted dataset.
ANSWER_REVEALING_FIELDS = ("cue", "rubric", "thinking")

# The source `language` field is the spoken language of the clip, written as
# ISO 639-1 codes joined by "|". One row uses the country code "kr" for Korean.
LANGUAGE_ALIASES = {"kr": "ko"}
LANGUAGE_TO_MTEB = {
    "en": "eng-Latn",
    "zh": "zho-Hans",
    "ja": "jpn-Jpan",
    "ko": "kor-Hang",
    "it": "ita-Latn",
    "de": "deu-Latn",
    "fr": "fra-Latn",
    "es": "spa-Latn",
    "ru": "rus-Cyrl",
}

DROP_MULTI_ANSWER = (
    "The source answer lists several options, so no single option is correct."
)
DROP_ANSWER_NOT_AN_OPTION = (
    "The source answer string is not identical to any option after whitespace "
    "normalization."
)
DROP_DUPLICATE_OPTIONS = "Two options are identical after case and whitespace folding."
DROP_EMPTY_FIELD = "The question or answer is empty."
DROP_TOO_FEW_OPTIONS = "Fewer than two non-empty options remain."
DROP_AUDIO = "The audio file is missing, empty, or cannot be decoded."


@dataclass
class BuildResult:
    """Converted reranking rows plus the audit trail."""

    queries: list[dict[str, Any]] = field(default_factory=list)
    documents: dict[str, str] = field(default_factory=dict)
    qrels: list[dict[str, Any]] = field(default_factory=list)
    top_ranked: list[dict[str, Any]] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    row_log: list[dict[str, Any]] = field(default_factory=list)


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def document_id(text: str) -> str:
    """Identify a candidate by its exact answer string."""
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def candidate_order(query_id: str, doc_ids: list[str]) -> list[str]:
    """Order candidates by a hash so that position is independent of the label."""
    return sorted(
        doc_ids,
        key=lambda doc_id: hashlib.sha256(f"{query_id}:{doc_id}".encode()).digest(),
    )


def parse_languages(value: str | None) -> list[str]:
    """Map the source spoken-language field to sorted ISO 639-1 codes."""
    if value is None:
        return []
    codes = sorted({LANGUAGE_ALIASES.get(code, code) for code in value.split("|")})
    unknown = [code for code in codes if code not in LANGUAGE_TO_MTEB]
    if unknown:
        raise ValueError(f"Unknown spoken language codes: {unknown}")
    return codes


def normalize_row(row: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str], str]:
    """Validate one source row.

    Returns the normalized row (or None when dropped), the list of repairs, and
    the drop reason (empty when retained).
    """
    missing = [name for name in REQUIRED_FIELDS if name not in row]
    if missing:
        raise ValueError(f"Row {row.get('id')!r} is missing fields: {missing}")
    if not isinstance(row["choices"], list) or not all(
        isinstance(choice, str) for choice in row["choices"]
    ):
        raise ValueError(f"Row {row['id']!r} has malformed choices")

    repairs = []
    question = _clean(row["question"])
    answer_raw = row["answer"]
    answer = _clean(answer_raw)
    choices = [_clean(choice) for choice in row["choices"]]
    if question != row["question"]:
        repairs.append("question_whitespace")
    if choices != row["choices"]:
        repairs.append("option_whitespace")
    if answer != answer_raw:
        repairs.append("answer_whitespace")
    if "" in choices:
        choices = [choice for choice in choices if choice]
        repairs.append("removed_empty_option")

    if not question or not answer:
        return None, repairs, DROP_EMPTY_FIELD
    if len(choices) < 2:
        return None, repairs, DROP_TOO_FEW_OPTIONS
    if len({_fold(choice) for choice in choices}) != len(choices):
        return None, repairs, DROP_DUPLICATE_OPTIONS
    if choices.count(answer) != 1:
        lines = [_clean(line) for line in answer_raw.splitlines() if line.strip()]
        if len(lines) > 1 and all(line in choices for line in lines):
            return None, repairs, DROP_MULTI_ANSWER
        return None, repairs, DROP_ANSWER_NOT_AN_OPTION

    return (
        {
            "id": row["id"],
            "question": question,
            "choices": choices,
            "answer": answer,
            "languages": parse_languages(row["language"]),
        },
        repairs,
        "",
    )


def load_metadata(path: Path) -> list[dict[str, Any]]:
    """Read the JSON Lines metadata and discard the answer revealing fields."""
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                rows.append(
                    {
                        key: value
                        for key, value in row.items()
                        if key not in ANSWER_REVEALING_FIELDS
                    }
                )
    return rows


def compare_with_archive_metadata(
    rows: list[dict[str, Any]], archive_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check that the GitHub metadata and the Hub archive describe the same items.

    IDs and audio paths must be identical. Differences in any other field are
    returned so that they end up in the log.
    """
    audio_paths = {row["id"]: row["audio_path"] for row in rows}
    archive = {row["id"]: row for row in archive_rows}
    if len(archive) != len(archive_rows) or len(audio_paths) != len(rows):
        raise ValueError("Duplicate source IDs")
    if set(audio_paths) != set(archive):
        raise ValueError(
            "The GitHub metadata and the Hub archive metadata list different IDs: "
            f"{sorted(set(audio_paths) ^ set(archive))[:10]}"
        )
    mismatched = sorted(
        row_id
        for row_id, audio_path in audio_paths.items()
        if audio_path != archive[row_id]["audio_path"]
    )
    if mismatched:
        raise ValueError(f"Audio paths differ between the sources: {mismatched[:10]}")

    differences: dict[str, list[str]] = {}
    for row in rows:
        other = archive[row["id"]]
        for key in sorted(set(row) | set(other)):
            if row.get(key) != other.get(key):
                differences.setdefault(key, []).append(row["id"])
    return {"rows": len(rows), "fields_that_differ": differences}


def check_audio_files(rows: list[dict[str, Any]], audio_dir: Path) -> None:
    """Check that the extracted archive holds exactly the clips of the metadata."""
    expected = {Path(row["audio_path"]).name for row in rows}
    found = {path.name for path in audio_dir.iterdir() if path.suffix == ".wav"}
    if expected != found:
        raise ValueError(
            f"Metadata and archive disagree on the audio files: "
            f"{len(expected - found)} missing, {len(found - expected)} unexpected, "
            f"for example {sorted(expected ^ found)[:10]}"
        )


def encode_audio(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Fully decode one WAV file and re-encode it losslessly as FLAC.

    The FLAC bytes are decoded again and compared sample by sample with the
    source so the conversion cannot alter the audio.
    """
    decoder = AudioDecoder(str(path))
    codec = decoder.metadata.codec
    if codec not in LOSSLESS_PCM_CODECS:
        raise ValueError(f"unsupported source codec {codec}")
    decoded = decoder.get_all_samples()
    samples, sample_rate = decoded.data, decoded.sample_rate
    if samples.shape[-1] == 0:
        raise ValueError("no audio frames")
    if not torch.isfinite(samples).all():
        raise ValueError("non-finite samples")

    flac_bytes = (
        AudioEncoder(samples, sample_rate=sample_rate)
        .to_tensor(format="flac")
        .numpy()
        .tobytes()
    )
    restored = AudioDecoder(flac_bytes).get_all_samples()
    if restored.sample_rate != sample_rate or not torch.equal(restored.data, samples):
        raise ValueError("FLAC round trip differs from the source samples")

    return flac_bytes, {
        "duration_seconds": samples.shape[-1] / sample_rate,
        "sample_rate": sample_rate,
        "channels": samples.shape[0],
        "source_codec": codec,
        "num_frames": samples.shape[-1],
        "peak_abs": float(samples.abs().max()),
        "source_wav_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build(rows: list[dict[str, Any]], audio_dir: Path | None) -> BuildResult:
    """Validate every source row and convert the retained ones."""
    if len(rows) != EXPECTED_SOURCE_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_SOURCE_ROWS} source rows, got {len(rows)}"
        )
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source IDs")
    if len({Path(row["audio_path"]).name for row in rows}) != len(rows):
        raise ValueError("Two source rows share an audio file")
    if audio_dir is not None:
        check_audio_files(rows, audio_dir)

    result = BuildResult()
    for source_index, row in enumerate(rows):
        normalized, repairs, reason = normalize_row(row)
        audio_name = Path(row["audio_path"]).name
        audio_bytes = None
        audio_info: dict[str, Any] = {}
        if normalized is not None and audio_dir is not None:
            try:
                audio_bytes, audio_info = encode_audio(audio_dir / audio_name)
            except Exception as error:  # noqa: BLE001 - every failure is a drop reason
                normalized = None
                reason = f"{DROP_AUDIO} ({type(error).__name__}: {error})"

        provenance = {
            "query_id": row["id"],
            "source_index": source_index,
            "audio_file": audio_name,
            "modality": row["modality"],
            "category": row["category"],
            "sub_category": row["sub-category"],
            "source_language": row["language"],
            "source": row["source"],
            "url": row["url"],
            "timestamp": row["timestamp"],
        }
        log_entry = provenance | {
            "status": "retained" if normalized is not None else "dropped",
            "reason": reason,
            "repairs": repairs,
            "num_source_options": len(row["choices"]),
        }
        if normalized is None:
            result.exclusions.append(
                provenance
                | {
                    "reason": reason,
                    "question": row["question"],
                    "choices": row["choices"],
                    "answer": row["answer"],
                }
            )
            result.row_log.append(log_entry)
            continue

        query_id = normalized["id"]
        choices = normalized["choices"]
        doc_ids = [document_id(choice) for choice in choices]
        for doc_id, choice in zip(doc_ids, choices, strict=True):
            if result.documents.setdefault(doc_id, choice) != choice:
                raise ValueError(f"Document ID collision for {choice!r}")
        answer_id = document_id(normalized["answer"])
        ordered = candidate_order(query_id, doc_ids)

        query: dict[str, Any] = {"id": query_id, "text": normalized["question"]}
        if audio_dir is not None:
            query["audio"] = {"bytes": audio_bytes, "path": f"{query_id}.flac"}
        result.queries.append(query)
        result.qrels.append({"query-id": query_id, "corpus-id": answer_id, "score": 1})
        result.top_ranked.append({"query-id": query_id, "corpus-ids": ordered})
        result.metadata.append(
            provenance
            | {
                "languages": normalized["languages"],
                "question": normalized["question"],
                "choices": choices,
                "answer": normalized["answer"],
                "num_options": len(choices),
                "answer_rank_in_candidates": ordered.index(answer_id),
                "repairs": repairs,
            }
            | {key: audio_info.get(key) for key in _AUDIO_KEYS}
        )
        result.row_log.append(log_entry | {"num_options": len(choices)} | audio_info)

    _validate_build(result)
    return result


_AUDIO_KEYS = (
    "duration_seconds",
    "sample_rate",
    "channels",
    "source_codec",
    "source_wav_sha256",
)


def _validate_build(result: BuildResult) -> None:
    query_ids = [query["id"] for query in result.queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs")
    if not (len(query_ids) == len(result.qrels) == len(result.top_ranked)):
        raise ValueError("Inconsistent reranking row counts")
    if len(result.queries) + len(result.exclusions) != EXPECTED_SOURCE_ROWS:
        raise ValueError("Retained and excluded rows do not add up to the source")
    for qrel, top_ranked in zip(result.qrels, result.top_ranked, strict=True):
        candidates = top_ranked["corpus-ids"]
        if qrel["query-id"] != top_ranked["query-id"]:
            raise ValueError("Misaligned qrels and candidate lists")
        if not 2 <= len(candidates) == len(set(candidates)):
            raise ValueError(f"Invalid candidate list for {qrel['query-id']}")
        if candidates.count(qrel["corpus-id"]) != 1:
            raise ValueError(f"Gold answer is not a candidate of {qrel['query-id']}")
        if any(doc_id not in result.documents for doc_id in candidates):
            raise ValueError(f"Unknown candidate for {qrel['query-id']}")


def summarize(result: BuildResult) -> dict[str, Any]:
    """Compute construction statistics for the log and the console."""
    option_counts = Counter(row["num_options"] for row in result.metadata)
    retained = len(result.metadata)
    chance = sum(1 / row["num_options"] for row in result.metadata) / retained
    languages = Counter(
        language for row in result.metadata for language in row["languages"]
    )
    summary: dict[str, Any] = {
        "source_rows": EXPECTED_SOURCE_ROWS,
        "retained_queries": retained,
        "dropped_rows": len(result.exclusions),
        "dropped_by_reason": dict(
            Counter(row["reason"].split(" (")[0] for row in result.exclusions)
        ),
        "dropped_ids": {row["query_id"]: row["reason"] for row in result.exclusions},
        "repairs": dict(
            Counter(repair for row in result.row_log for repair in row["repairs"])
        ),
        "repaired_retained_rows": sum(bool(row["repairs"]) for row in result.metadata),
        "documents": len(result.documents),
        "candidates": sum(len(row["corpus-ids"]) for row in result.top_ranked),
        "options_per_query": {str(k): v for k, v in sorted(option_counts.items())},
        "chance_accuracy": chance,
        "answer_rank_in_candidates": {
            str(k): v
            for k, v in sorted(
                Counter(
                    row["answer_rank_in_candidates"] for row in result.metadata
                ).items()
            )
        },
        "spoken_languages": dict(sorted(languages.items())),
        "queries_without_spoken_language": sum(
            not row["languages"] for row in result.metadata
        ),
        "mteb_languages": sorted(LANGUAGE_TO_MTEB[code] for code in languages),
        "modality": dict(Counter(row["modality"] for row in result.metadata)),
        "category": dict(Counter(row["category"] for row in result.metadata)),
        "source_site": dict(Counter(row["source"] for row in result.metadata)),
    }
    durations = [
        row["duration_seconds"]
        for row in result.metadata
        if row["duration_seconds"] is not None
    ]
    if durations:
        quantiles = statistics.quantiles(durations, n=20)
        summary["audio"] = {
            "total_seconds": sum(durations),
            "min_seconds": min(durations),
            "p05_seconds": quantiles[0],
            "median_seconds": statistics.median(durations),
            "mean_seconds": statistics.mean(durations),
            "p95_seconds": quantiles[-1],
            "max_seconds": max(durations),
            "sample_rates": dict(
                Counter(str(row["sample_rate"]) for row in result.metadata)
            ),
            "channels": dict(Counter(str(row["channels"]) for row in result.metadata)),
            "source_codecs": dict(
                Counter(row["source_codec"] for row in result.metadata)
            ),
            "unique_audio": len({row["source_wav_sha256"] for row in result.metadata}),
            "flac_bytes": sum(len(q["audio"]["bytes"]) for q in result.queries),
        }
    return summary


def as_datasets(result: BuildResult) -> dict[str, DatasetDict]:
    """Assemble the standard MTEB retrieval configurations."""
    queries = Dataset.from_list(result.queries)
    if "audio" in queries.column_names:
        queries = queries.cast_column("audio", Audio())
    corpus = Dataset.from_list(
        [
            {"id": doc_id, "text": result.documents[doc_id]}
            for doc_id in sorted(result.documents)
        ]
    )
    for row in result.metadata + result.exclusions:
        if any(key in row for key in ANSWER_REVEALING_FIELDS):
            raise ValueError("An answer revealing field reached the output")
    datasets = {
        "queries": DatasetDict({"test": queries}),
        "corpus": DatasetDict({"test": corpus}),
        "qrels": DatasetDict({"test": Dataset.from_list(result.qrels)}),
        "top_ranked": DatasetDict({"test": Dataset.from_list(result.top_ranked)}),
        "metadata": DatasetDict({"test": Dataset.from_list(result.metadata)}),
    }
    if result.exclusions:
        datasets["exclusions"] = DatasetDict(
            {"test": Dataset.from_list(result.exclusions)}
        )
    return datasets


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")


def _find_audio_dir(root: Path, sample_name: str) -> Path:
    matches = sorted(root.rglob(sample_name))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {sample_name} under {root}, found {len(matches)}"
        )
    return matches[0].parent


def _download_metadata(source_dir: Path) -> Path:
    """Fetch the pinned GitHub metadata and verify its SHA-256."""
    meta = source_dir / META_FILE
    if not meta.is_file():
        source_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(META_URL, timeout=120) as response:
            meta.write_bytes(response.read())
    digest = hashlib.sha256(meta.read_bytes()).hexdigest()
    if digest != META_SHA256:
        meta.unlink()
        raise ValueError(
            f"{META_URL} has SHA-256 {digest}, expected {META_SHA256}. "
            "The file was removed."
        )
    return meta


def _download(
    work_dir: Path, *, download_audio: bool
) -> tuple[Path, Path, Path | None]:
    source_dir = work_dir / "source"
    meta = _download_metadata(source_dir)
    archive_meta = Path(
        hf_hub_download(
            repo_id=SOURCE_DATASET,
            repo_type="dataset",
            revision=SOURCE_REVISION,
            filename=ARCHIVE_META_FILE,
            local_dir=source_dir,
        )
    )
    if not download_audio:
        return meta, archive_meta, None
    extracted = work_dir / "extracted"
    if not extracted.is_dir():
        archive = Path(
            hf_hub_download(
                repo_id=SOURCE_DATASET,
                repo_type="dataset",
                revision=SOURCE_REVISION,
                filename=AUDIO_ARCHIVE,
                local_dir=source_dir,
            )
        )
        print(f"Extracting {archive} into {extracted}")
        _safe_extract(archive, extracted)
    return meta, archive_meta, extracted


def _card_body(summary: dict[str, Any]) -> str:
    audio = summary["audio"]
    options = ", ".join(
        f"{count} with {number}"
        for number, count in summary["options_per_query"].items()
    )
    option_numbers = [int(number) for number in summary["options_per_query"]]
    if summary["dropped_ids"]:
        dropped = (
            f"{summary['dropped_rows']} of {summary['source_rows']} source rows "
            "were dropped and are listed in the `exclusions` configuration:\n\n"
            + "\n".join(
                f"- `{query_id}`: {reason}"
                for query_id, reason in summary["dropped_ids"].items()
            )
        )
        exclusions = (
            "\n- `exclusions`: every source row that was dropped, with the reason."
        )
    else:
        dropped = (
            f"All {summary['source_rows']:,} source rows pass these checks, so "
            "no row is dropped."
        )
        exclusions = ""
    corrected = ", ".join(f"`{row_id}`" for row_id in summary["corrected_answers"])
    return f"""
# MMAR for MTEB

This repository is a deterministic MTEB normalization of MMAR, a benchmark of
1,000 human curated audio question answer items over real internet audio
covering speech, sound, music, and their mixes
([paper](https://arxiv.org/abs/2505.13032)).

- Questions, options, and answers come from
  [`{META_FILE}`](https://github.com/{META_REPO}/blob/{META_COMMIT}/{META_FILE})
  in the authors' GitHub repository `{META_REPO}` at commit `{META_COMMIT}`.
- Audio comes from `{AUDIO_ARCHIVE}` in
  [`{SOURCE_DATASET}`](https://huggingface.co/datasets/{SOURCE_DATASET}) at
  revision `{SOURCE_REVISION}`.

The GitHub file is newer than the `{ARCHIVE_META_FILE}` stored next to the audio.
It lists the same {summary["source_rows"]:,} items and audio paths, and corrects
the answer of {len(summary["corrected_answers"])} items ({corrected}). Earlier
revisions of this repository were built from the older file and left those
items out.

Each item is a reranking problem. The query is the audio clip together
with the written question. The candidates are the answer options of that item,
exactly one of which is relevant, and the `top_ranked` list restricts ranking to
those options. Top 1 accuracy therefore equals the multiple choice accuracy of
the source benchmark.

## Contents

- `queries`: `id`, `text` (the question), `audio` ({summary["retained_queries"]} rows).
- `corpus`: `id`, `text`. One document per distinct answer string
  ({summary["documents"]} rows). The `id` is a hash of the text.
- `qrels`: one relevant document per query.
- `top_ranked`: the candidate documents of each query, ordered by a hash of the
  query and document IDs so that position is independent of the label.
- `metadata`: source index, modality, category, sub category, spoken language,
  source URL and timestamp, original options and answer, audio properties.{exclusions}

The `cue`, `rubric`, and `thinking` fields of the GitHub metadata describe the
answer and are not included in any configuration.

Queries have {min(option_numbers)} to {max(option_numbers)} options ({options}). The chance accuracy of a
uniform random ranking is {summary["chance_accuracy"]:.4f}. The audio totals
{audio["total_seconds"] / 3600:.2f} hours, with clips from
{audio["min_seconds"]:.1f} to {audio["max_seconds"]:.1f} seconds (median
{audio["median_seconds"]:.1f}).

## Construction

Generated by `scripts/data/mmar/create_data.py` in MTEB.

1. Download `{META_FILE}` (SHA-256 `{META_SHA256}`) and `{AUDIO_ARCHIVE}` at
   the pinned revisions. Check that both sources list the same item IDs and
   audio paths, and that the archive holds exactly one file per item.
2. Collapse whitespace in questions, options, and answers. Remove empty options.
3. Keep a row only if its answer is identical to exactly one option, no two
   options are equal after case folding, and the audio decodes completely.
4. Store each clip as FLAC at the source sample rate and channel count. The
   FLAC is decoded and compared with the source samples, so the audio is
   unchanged.

{dropped}

The `language` field of the source gives the spoken language of a clip, if any.
Questions and options are written in English, with one item in Chinese.

## License and citation

The source dataset is released under CC BY NC 4.0 on the Hugging Face Hub, and
this derivative keeps that license. The GitHub repository of the same authors
states no separate license for its metadata file. The clips are excerpts of videos from YouTube and Bilibili, and
the rights to the underlying recordings remain with their owners. Review the
[source dataset card](https://huggingface.co/datasets/{SOURCE_DATASET}) before
reuse.

```bibtex
@inproceedings{{ma_mmar_2025,
  author = {{Ma, Ziyang and Ma, Yinghao and Zhu, Yanqiao and Yang, Chen and Chao, Yi-Wen and Xu, Ruiyang and Chen, Wenxi and Chen, Yuanzhe and Chen, Zhuo and Cong, Jian and Li, Kai and Li, Keliang and Li, Siyou and Li, Xinfeng and Li, Xiquan and Lian, Zheng and Liang, Yuzhe and Liu, Minghao and Niu, Zhikang and Wang, Tianrui and Wang, Yuping and Wang, Yuxuan and Wu, Yihao and Yang, Guanrou and Yu, Jianwei and Yuan, Ruibin and Zheng, Zhisheng and Zhou, Ziya and Zhu, Haina and Xue, Wei and Benetos, Emmanouil and Yu, Kai and Chng, Eng-Siong and Chen, Xie}},
  booktitle = {{Advances in Neural Information Processing Systems 38}},
  doi = {{10.52202/085713-2252}},
  title = {{MMAR: A Challenging Benchmark for Deep Reasoning in Speech, Audio, Music, and Their Mix}},
  year = {{2025}},
}}
```
"""


def _push(
    datasets: dict[str, DatasetDict],
    summary: dict[str, Any],
    repo_id: str,
    *,
    private: bool,
) -> str:
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    for config_name, dataset in datasets.items():
        dataset.push_to_hub(repo_id, config_name=config_name, private=private)
        print(f"Pushed {repo_id}/{config_name}")

    if "exclusions" not in datasets and api.file_exists(
        repo_id, "exclusions/test-00000-of-00001.parquet", repo_type="dataset"
    ):
        api.delete_folder(
            "exclusions",
            repo_id,
            repo_type="dataset",
            commit_message="Remove the exclusions config, no source row is dropped",
        )

    card = DatasetCard.load(repo_id, repo_type="dataset")
    for key in ("configs", "dataset_info"):
        entries = card.data.get(key)
        if isinstance(entries, list):
            card.data[key] = [
                entry for entry in entries if entry["config_name"] in datasets
            ]
    card.data.license = "cc-by-nc-4.0"
    card.data.language = sorted(summary["spoken_languages"])
    card.data.task_categories = ["audio-text-to-text", "question-answering"]
    card.data.source_datasets = [SOURCE_DATASET]
    card.data.tags = ["mteb", "audio", "text", "reranking"]
    card.data.pretty_name = "MMAR for MTEB"
    card.text = _card_body(summary)
    card.push_to_hub(
        repo_id, repo_type="dataset", commit_message="Document MMAR MTEB normalization"
    )
    info = api.dataset_info(repo_id)
    if info.private is not private:
        raise RuntimeError(f"{repo_id} visibility differs from the requested one")
    return info.sha


def main() -> None:
    """Build, log, and optionally export or push the dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/mmar-mteb"))
    parser.add_argument(
        "--audio-dir", type=Path, help="Existing directory with the extracted WAVs"
    )
    parser.add_argument(
        "--download-audio",
        action="store_true",
        help="Download and extract the pinned 3 GB audio archive",
    )
    parser.add_argument("--save-to-disk", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--repo-id", help="Target Hub dataset, e.g. USER/MMAR-MTEB")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create the Hub repository as public (default: private)",
    )
    parser.add_argument(
        "--log-dir", type=Path, default=Path("results/mmar/create_data")
    )
    args = parser.parse_args()
    if args.push and not args.repo_id:
        parser.error("--push requires --repo-id")

    started = time.time()
    meta_path, archive_meta_path, extracted = _download(
        args.work_dir, download_audio=args.download_audio and args.audio_dir is None
    )
    rows = load_metadata(meta_path)
    comparison = compare_with_archive_metadata(
        rows, json.loads(archive_meta_path.read_text(encoding="utf-8"))
    )
    audio_dir = args.audio_dir
    if audio_dir is None and extracted is not None:
        audio_dir = _find_audio_dir(extracted, Path(rows[0]["audio_path"]).name)
    if (args.push or args.save_to_disk) and audio_dir is None:
        parser.error("Packaging needs --download-audio or --audio-dir")

    result = build(rows, audio_dir)
    summary = summarize(result)
    summary |= {
        "meta_url": META_URL,
        "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
        "audio_dataset": SOURCE_DATASET,
        "audio_revision": SOURCE_REVISION,
        "archive_meta_sha256": hashlib.sha256(
            archive_meta_path.read_bytes()
        ).hexdigest(),
        "comparison_with_archive_metadata": comparison,
        "corrected_answers": comparison["fields_that_differ"].get("answer", []),
        "audio_files_checked_against_archive": audio_dir is not None,
        "parameters": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }

    if audio_dir is not None:
        datasets = as_datasets(result)
        if args.save_to_disk:
            for config_name, dataset in datasets.items():
                dataset.save_to_disk(args.work_dir / "export" / config_name)
        if args.push:
            summary["hub_repo"] = args.repo_id
            summary["hub_private"] = not args.public
            summary["hub_revision"] = _push(
                datasets, summary, args.repo_id, private=not args.public
            )
            print(f"Pushed {args.repo_id}@{summary['hub_revision']}")

    summary["elapsed_seconds"] = time.time() - started
    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / "rows.jsonl").open("w", encoding="utf-8") as file:
        for entry in result.row_log:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    (args.log_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
