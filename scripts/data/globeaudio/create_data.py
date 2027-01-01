#!/usr/bin/env python3
"""Build the GlobeAudio audio + text to text multiple-choice reranking dataset.

GlobeAudio (https://arxiv.org/abs/2606.08194) holds 5,637 four-option questions
written by native speakers over 20 to 40 second clips of natural speech in six
language configurations. Each retained item becomes one query (audio clip and
written question) whose candidates are the four options of that item.

The default invocation reads only the text columns of the pinned source
revision, applies every filter, and prints the selection statistics:

    python scripts/data/globeaudio/create_data.py

Packaging the audio needs the 12.5 GB source parquet files:

    python scripts/data/globeaudio/create_data.py --source-dir=/path/to/snapshot --audio --push --repo-id=USER/GlobeAudio-MTEB --public

Every run writes a per row log (`rows.jsonl`) and a `summary.json` to
`--log-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SOURCE_DATASET = "iNLP-Lab/GlobeAudio"
SOURCE_REVISION = "31015d8f0bbf746fb8f5f62a252b7c9ef04d22d7"
# Source configuration name to MTEB language code. Singlish (`sg`) has no ISO
# 639-3 code and is tagged as English.
SUBSETS = {
    "en": "eng-Latn",
    "zh": "zho-Hans",
    "sg": "eng-Latn",
    "ru": "rus-Cyrl",
    "th": "tha-Thai",
    "bn": "ben-Beng",
}
EXPECTED_SOURCE_ROWS = {
    "en": 1274,
    "zh": 1072,
    "sg": 503,
    "ru": 924,
    "th": 1145,
    "bn": 719,
}
OPTION_COLUMNS = ("option1", "option2", "option3", "option4")
TEXT_COLUMNS = ("question", *OPTION_COLUMNS, "target")
QUERIES_PER_SUBSET = 333
LOSSLESS_PCM_CODECS = {"pcm_s16le", "pcm_s24le"}

DROP_EMPTY_FIELD = "The question, the answer, or an option is empty."
DROP_DUPLICATE_OPTIONS = "Two options are identical after case and whitespace folding."
DROP_ANSWER_NOT_AN_OPTION = (
    "The answer is not identical to exactly one option after whitespace normalization."
)
DROP_UNDETERMINABLE = (
    "An option states that the answer cannot be determined from the clip."
)
DROP_REPEATED_TEMPLATE = (
    "Another retained item has the same question and the same four options."
)
DROP_NOT_SAMPLED = "Valid, but outside the deterministic per language sample."

# Options that deny answerability, matched against the folded option text. In
# the source such options are frequent in `zh` and `bn` and never the answer
# there, so they shrink the choice to three options without using the audio.
UNDETERMINABLE_PATTERNS = {
    "en": r"^(it )?(cannot|can't|can not) be (determined|inferred|known|told)",
    "sg": r"^(it )?(cannot|can't|can not) be (determined|inferred|known|told)",
    "zh": r"^((无法|不能)(判断|确定|推断|得知)|不确定$)",
    "ru": r"^невозможно (определить|понять|ответить|сказать)",
    "th": r"^(ไม่สามารถ(บอก|ระบุ|ตอบ|สรุป|กล่าว)|ไม่ได้กล่าวถึง|ไม่ทราบ$)",
    "bn": r"^(অনির্দিষ্ট|উল্লেখ করা হয়নি)$",
}

# Keyword heuristic for a coarse question type. The source has no category
# column, so this label exists only to break scores down and is not validated.
QUESTION_TYPE_KEYWORDS = {
    "emotion_tone": {
        "en": "emotion|tone|feel|mood|attitude|sentiment|sarcas|express",
        "zh": "语气|情绪|情感|态度|语调|心情|感受|感觉",
        "ru": "тон|эмоци|настроени|чувств|интонац|отношени",
        "th": "น้ำเสียง|อารมณ์|รู้สึก|โทนเสียง|ท่าที",
        "bn": "সুর|আবেগ|অনুভূতি|মেজাজ|মনোভাব|মজা",
    },
    "counting": {
        "en": "how many|how often|number of|how much",
        "zh": "多少|几",
        "ru": "сколько",
        "th": "กี่|เท่าไร|เท่าไหร่",
        "bn": "কত|কয়",
    },
    "background_sound": {
        "en": "background|sound|noise|heard|music",
        "zh": "背景|声音|噪|音乐|音效",
        "ru": "фон|звук|шум|музык",
        "th": "พื้นหลัง|เสียงดนตรี|เสียงอะไร|เสียงประกอบ",
        "bn": "পটভূমি|শব্দ|আওয়াজ|সঙ্গীত|ব্যাকগ্রাউন্ড",
    },
    "speaker_trait": {
        "en": "gender|accent|how old|age |speaker's age|who is speaking",
        "zh": "性别|口音|年龄|身份",
        "ru": "пол |акцент|возраст",
        "th": "เพศ|สำเนียง|อายุ",
        "bn": "লিঙ্গ|বয়স|উচ্চারণ",
    },
}
QUESTION_TYPE_KEYWORDS = {
    name: by_lang | {"sg": by_lang["en"]}
    for name, by_lang in QUESTION_TYPE_KEYWORDS.items()
}


def _clean(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def _fold(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def _order_key(*parts: str) -> bytes:
    return hashlib.sha256(":".join(parts).encode()).digest()


def document_id(text: str) -> str:
    """Identify a candidate by its exact answer string."""
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def question_type(subset: str, question: str) -> str:
    """Coarse keyword label of what a question asks about."""
    folded = _fold(question)
    for name, by_lang in QUESTION_TYPE_KEYWORDS.items():
        if re.search(_fold(by_lang[subset]), folded):
            return name
    return "content"


def validate(subset: str, row: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Normalize one source row. Returns (row, "") or (None, drop reason)."""
    question = _clean(row["question"])
    options = [_clean(row[column]) for column in OPTION_COLUMNS]
    answer = _clean(row["target"])
    if not question or not answer or not all(options):
        return None, DROP_EMPTY_FIELD
    folded = [_fold(option) for option in options]
    if len(set(folded)) != len(options):
        return None, DROP_DUPLICATE_OPTIONS
    if options.count(answer) != 1:
        return None, DROP_ANSWER_NOT_AN_OPTION
    pattern = re.compile(_fold(UNDETERMINABLE_PATTERNS[subset]))
    if any(pattern.search(option) for option in folded):
        return None, DROP_UNDETERMINABLE
    return (
        {
            "question": question,
            "options": options,
            "answer": answer,
            "source_answer_position": options.index(answer) + 1,
            "template": (_fold(question), tuple(sorted(folded))),
        },
        "",
    )


def select(text_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Decide the fate of every source row. One log entry per row."""
    log = []
    for subset, rows in text_rows.items():
        if len(rows) != EXPECTED_SOURCE_ROWS[subset]:
            raise ValueError(f"{subset}: expected {EXPECTED_SOURCE_ROWS[subset]} rows")
        entries = []
        for index, row in enumerate(rows):
            normalized, reason = validate(subset, row)
            entries.append(
                {
                    "query_id": f"{subset}-{index:04d}",
                    "subset": subset,
                    "source_index": index,
                    "status": "dropped" if reason else "candidate",
                    "reason": reason,
                    "normalized": normalized,
                    "source": row,
                }
            )
        ordered = sorted(
            (entry for entry in entries if entry["normalized"]),
            key=lambda entry: _order_key(subset, str(entry["source_index"])),
        )
        seen_templates = set()
        kept = 0
        for entry in ordered:
            template = entry["normalized"]["template"]
            if template in seen_templates:
                entry["status"], entry["reason"] = "dropped", DROP_REPEATED_TEMPLATE
            elif kept >= QUERIES_PER_SUBSET:
                seen_templates.add(template)
                entry["status"], entry["reason"] = "dropped", DROP_NOT_SAMPLED
            else:
                seen_templates.add(template)
                entry["status"] = "retained"
                kept += 1
        if kept != QUERIES_PER_SUBSET:
            raise ValueError(f"{subset}: only {kept} items pass the filters")
        log.extend(entries)
    return log


def encode_audio(data: bytes) -> tuple[bytes, str, dict[str, Any]]:
    """Fully decode one clip and return the bytes to store.

    PCM WAV clips are stored as FLAC and the FLAC is decoded again and compared
    sample by sample with the source. MP3 clips are stored unchanged.
    """
    import torch
    from torchcodec.decoders import AudioDecoder
    from torchcodec.encoders import AudioEncoder

    decoder = AudioDecoder(data)
    codec = decoder.metadata.codec
    decoded = decoder.get_all_samples()
    samples, sample_rate = decoded.data, decoded.sample_rate
    if samples.shape[-1] == 0 or not torch.isfinite(samples).all():
        raise ValueError("empty or non-finite audio")
    if codec in LOSSLESS_PCM_CODECS:
        stored = (
            AudioEncoder(samples, sample_rate=sample_rate)
            .to_tensor(format="flac")
            .numpy()
            .tobytes()
        )
        restored = AudioDecoder(stored).get_all_samples()
        if restored.sample_rate != sample_rate or not torch.equal(
            restored.data, samples
        ):
            raise ValueError("FLAC round trip differs from the source samples")
        extension = "flac"
    elif codec == "mp3":
        stored, extension = data, "mp3"
    else:
        raise ValueError(f"unsupported source codec {codec}")
    return (
        stored,
        extension,
        {
            "duration_seconds": samples.shape[-1] / sample_rate,
            "sample_rate": sample_rate,
            "channels": samples.shape[0],
            "source_codec": codec,
            "stored_format": extension,
            "stored_bytes": len(stored),
            "source_audio_sha256": hashlib.sha256(data).hexdigest(),
        },
    )


def read_text_rows(source_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Read the text columns of every source configuration in file order."""
    import pyarrow.parquet as pq

    rows = {}
    for subset in SUBSETS:
        files = sorted((source_dir / "data" / subset).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files for {subset} in {source_dir}")
        rows[subset] = [
            row
            for file in files
            for row in pq.read_table(file, columns=list(TEXT_COLUMNS)).to_pylist()
        ]
    return rows


def iter_audio(source_dir: Path, subset: str):
    """Yield (source index, audio struct) in file order, one row group at a time."""
    import pyarrow.parquet as pq

    index = 0
    for file in sorted((source_dir / "data" / subset).glob("*.parquet")):
        parquet = pq.ParquetFile(file)
        for group in range(parquet.metadata.num_row_groups):
            column = parquet.read_row_group(group, columns=["audio"]).column("audio")
            for audio in column.to_pylist():
                yield index, audio
                index += 1


def build_subset(
    subset: str, entries: list[dict[str, Any]], source_dir: Path | None
) -> dict[str, list[dict[str, Any]]]:
    """Convert the retained rows of one language into reranking tables."""
    retained = {e["source_index"]: e for e in entries if e["status"] == "retained"}
    audio = {}
    if source_dir is not None:
        for index, item in iter_audio(source_dir, subset):
            if index in retained:
                stored, extension, info = encode_audio(item["bytes"])
                audio[index] = (stored, extension, info | {"audio_file": item["path"]})
    documents: dict[str, str] = {}
    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index in sorted(retained):
        entry = retained[index]
        normalized, query_id = entry["normalized"], entry["query_id"]
        doc_ids = [document_id(option) for option in normalized["options"]]
        for doc_id, option in zip(doc_ids, normalized["options"], strict=True):
            if documents.setdefault(doc_id, option) != option:
                raise ValueError(f"Document ID collision for {option!r}")
        answer_id = document_id(normalized["answer"])
        ordered = sorted(doc_ids, key=lambda doc_id: _order_key(query_id, doc_id))
        query: dict[str, Any] = {"id": query_id, "text": normalized["question"]}
        info: dict[str, Any] = {}
        if index in audio:
            stored, extension, info = audio[index]
            query["audio"] = {"bytes": stored, "path": f"{query_id}.{extension}"}
        tables["queries"].append(query)
        tables["qrels"].append(
            {"query-id": query_id, "corpus-id": answer_id, "score": 1}
        )
        tables["top_ranked"].append({"query-id": query_id, "corpus-ids": ordered})
        details = {
            "question_type": question_type(subset, normalized["question"]),
            "source_answer_position": normalized["source_answer_position"],
            "answer_rank_in_candidates": ordered.index(answer_id),
        } | info
        entry.update(details)
        tables["metadata"].append(
            {
                "query_id": query_id,
                "subset": subset,
                "source_index": index,
                "question": normalized["question"],
                "options": normalized["options"],
                "answer": normalized["answer"],
            }
            | details
        )
    tables["corpus"] = [
        {"id": doc_id, "text": documents[doc_id]} for doc_id in sorted(documents)
    ]
    return tables


def summarize(log: list[dict[str, Any]]) -> dict[str, Any]:
    """Selection and audio statistics for the log, the console, and the card."""
    summary: dict[str, Any] = {"subsets": {}}
    for subset in SUBSETS:
        entries = [entry for entry in log if entry["subset"] == subset]
        retained = [entry for entry in entries if entry["status"] == "retained"]
        undeterminable = [e for e in entries if e["reason"] == DROP_UNDETERMINABLE]
        pattern = re.compile(_fold(UNDETERMINABLE_PATTERNS[subset]))
        stats: dict[str, Any] = {
            "source_rows": len(entries),
            "retained": len(retained),
            "dropped_by_reason": dict(
                Counter(entry["reason"] for entry in entries if entry["reason"])
            ),
            "undeterminable_option_is_answer": sum(
                bool(pattern.search(_fold(entry["source"]["target"])))
                for entry in undeterminable
            ),
            "question_type": dict(Counter(e["question_type"] for e in retained)),
            "source_answer_position": dict(
                sorted(Counter(e["source_answer_position"] for e in retained).items())
            ),
            "answer_rank_in_candidates": dict(
                sorted(
                    Counter(e["answer_rank_in_candidates"] for e in retained).items()
                )
            ),
        }
        durations = [e["duration_seconds"] for e in retained if "source_codec" in e]
        if durations:
            stats["audio"] = {
                "hours": sum(durations) / 3600,
                "min_seconds": min(durations),
                "median_seconds": statistics.median(durations),
                "max_seconds": max(durations),
                "source_codecs": dict(Counter(e["source_codec"] for e in retained)),
                "sample_rates": dict(Counter(e["sample_rate"] for e in retained)),
                "channels": dict(Counter(e["channels"] for e in retained)),
                "stored_bytes": sum(e["stored_bytes"] for e in retained),
                "unique_clips": len({e["source_audio_sha256"] for e in retained}),
            }
        summary["subsets"][subset] = stats
    summary["source_rows"] = len(log)
    summary["retained"] = sum(s["retained"] for s in summary["subsets"].values())
    summary["dropped_by_reason"] = dict(
        Counter(entry["reason"] for entry in log if entry["reason"])
    )
    if all("audio" in stats for stats in summary["subsets"].values()):
        audio = [stats["audio"] for stats in summary["subsets"].values()]
        summary["audio_hours"] = sum(item["hours"] for item in audio)
        summary["stored_bytes"] = sum(item["stored_bytes"] for item in audio)
    return summary


def _card_body(summary: dict[str, Any]) -> str:
    rows = "\n".join(
        f"| `{subset}` | {SUBSETS[subset]} | {stats['source_rows']} | "
        f"{stats['retained']} | {stats['audio']['hours']:.2f} |"
        for subset, stats in summary["subsets"].items()
    )
    reasons = "\n".join(
        f"| {reason} | {count} |"
        for reason, count in sorted(summary["dropped_by_reason"].items())
    )
    return f"""
# GlobeAudio for MTEB

This repository is a deterministic MTEB conversion of a sample of
[`{SOURCE_DATASET}`](https://huggingface.co/datasets/{SOURCE_DATASET}) at
revision `{SOURCE_REVISION}`. GlobeAudio is a benchmark of 5,637 four option
questions written by native speakers about 20 to 40 second clips of natural
speech in English, Chinese, Singlish, Russian, Thai, and Bengali
([paper](https://arxiv.org/abs/2606.08194)).

Each retained item is a reranking problem. The query is the audio clip together
with the written question. The candidates are the four options of that item,
exactly one of which is relevant, and the `top_ranked` list restricts ranking to
those options. Top 1 accuracy equals multiple choice accuracy, and a uniform
random ranking scores 25%.

## Contents

One group of configurations per source language configuration:

| Subset | Language tag | Source rows | Retained | Audio hours |
|---|---|---|---|---|
{rows}

Singlish has no ISO 639-3 code, so `sg` is tagged as English.

- `<subset>-queries`: `id`, `text` (the question), `audio`.
- `<subset>-corpus`: `id`, `text`. One document per distinct option string of
  that subset. The `id` is a hash of the text.
- `<subset>-qrels`: one relevant document per query.
- `<subset>-top_ranked`: the four candidates of each query, ordered by a hash of
  the query and document IDs so that position is independent of the label.
- `metadata`: one row per retained query with the source row index, the source
  audio file name, the original options in source order, the answer, a keyword
  based `question_type`, and audio properties.
- `source_rows`: one row per source row with its status and drop reason.

Query IDs are `<subset>-<row index in the source configuration>`.

## Construction

Generated by `scripts/data/globeaudio/create_data.py` in MTEB.

1. Collapse whitespace in questions, options, and answers.
2. Keep a row only if the question and all four options are non-empty, the
   options are distinct after case folding, and the answer is identical to
   exactly one option.
3. Drop rows that offer an option saying the answer cannot be determined. In
   the source this option is frequent in Chinese and never correct there, so it
   reduces those items to three choices without listening.
4. Keep one row per identical question and option set. Several annotators
   reused a fixed question with fixed options, and some of those templates
   always have the same answer.
5. Order the remaining rows of each subset by the SHA-256 of
   `<subset>:<row index>` and keep the first {QUERIES_PER_SUBSET}.
6. Store 16 bit PCM clips as FLAC. Each FLAC is decoded and compared with the
   source samples, so the audio is unchanged. Clips that the source stores as
   MP3 are copied byte for byte.

| Drop reason | Rows |
|---|---|
{reasons}

`question_type` is a keyword heuristic over the question text (emotion or tone,
counting, background sound, speaker trait, content). The source has no category
labels and the heuristic was not validated by annotators.

## License and citation

The license of the audio is not specified. According to the paper the clips are
excerpts of the audio tracks of YouTube videos found through keyword search. The
source does not list the videos, and the rights to the underlying recordings
remain with their owners. The source authors release their dataset under CC BY
NC 4.0, which covers what they wrote (the questions and answer options) but not
the third party audio.
Review the [source dataset card](https://huggingface.co/datasets/{SOURCE_DATASET})
before reuse.

```bibtex
@article{{tan2026globeaudio,
  author = {{Tan, Ryner and Zhang, Wenxuan}},
  journal = {{arXiv preprint arXiv:2606.08194}},
  title = {{GlobeAudio: A Multilingual Multicultural Benchmark for Naturalistic Evaluation of Large Audio-Language Models}},
  year = {{2026}},
}}
```
"""


def _log_row(entry: dict[str, Any]) -> dict[str, Any]:
    row = {k: v for k, v in entry.items() if k not in ("normalized", "source")}
    return row | {column: entry["source"][column] for column in TEXT_COLUMNS}


def main() -> None:
    """Select, log, and optionally package and push the dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Local snapshot of the pinned source revision. Downloaded if omitted",
    )
    parser.add_argument(
        "--audio", action="store_true", help="Decode and package the audio"
    )
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--repo-id", help="Target Hub dataset")
    parser.add_argument("--public", action="store_true")
    parser.add_argument(
        "--log-dir", type=Path, default=Path("results/globeaudio/create_data")
    )
    args = parser.parse_args()
    if args.push and not (args.repo_id and args.audio):
        parser.error("--push requires --repo-id and --audio")

    from datasets import Audio, Dataset, DatasetDict
    from huggingface_hub import DatasetCard, HfApi, snapshot_download

    started = time.time()
    source_dir = args.source_dir
    if source_dir is None:
        source_dir = Path(
            snapshot_download(
                SOURCE_DATASET,
                repo_type="dataset",
                revision=SOURCE_REVISION,
                allow_patterns=None if args.audio else ["README.md"],
            )
        )
    if args.audio or args.source_dir is not None:
        text_rows = read_text_rows(source_dir)
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        root = f"datasets/{SOURCE_DATASET}@{SOURCE_REVISION}/data"
        text_rows = {
            subset: [
                row
                for file in sorted(fs.glob(f"{root}/{subset}/*.parquet"))
                for row in pq.ParquetFile(fs.open(file))
                .read(columns=list(TEXT_COLUMNS))
                .to_pylist()
            ]
            for subset in SUBSETS
        }

    log = select(text_rows)
    api = HfApi()
    private = not args.public
    if args.push:
        api.create_repo(
            args.repo_id, repo_type="dataset", private=private, exist_ok=True
        )
    metadata = []
    for subset in SUBSETS:
        entries = [entry for entry in log if entry["subset"] == subset]
        tables = build_subset(subset, entries, source_dir if args.audio else None)
        metadata.extend(tables.pop("metadata"))
        if args.push:
            for name, rows in tables.items():
                dataset = Dataset.from_list(rows)
                if name == "queries":
                    dataset = dataset.cast_column("audio", Audio())
                DatasetDict({"test": dataset}).push_to_hub(
                    args.repo_id, config_name=f"{subset}-{name}", private=private
                )
            print(f"Pushed {args.repo_id} {subset}", flush=True)
        del tables

    summary = summarize(log)
    summary |= {
        "source_dataset": SOURCE_DATASET,
        "source_revision": SOURCE_REVISION,
        "queries_per_subset": QUERIES_PER_SUBSET,
        "parameters": {key: str(value) for key, value in vars(args).items()},
    }
    log_rows = [_log_row(entry) for entry in log]
    if args.push:
        status_columns = ("query_id", "subset", "source_index", "status", "reason")
        extra = {
            "metadata": Dataset.from_list(metadata),
            "source_rows": Dataset.from_list(
                [{key: row[key] for key in status_columns} for row in log_rows]
            ),
        }
        for name, dataset in extra.items():
            DatasetDict({"test": dataset}).push_to_hub(
                args.repo_id, config_name=name, private=private
            )
        card = DatasetCard.load(args.repo_id, repo_type="dataset")
        card.data.license = "unknown"
        card.data.language = ["en", "zh", "ru", "th", "bn"]
        card.data.task_categories = ["audio-text-to-text", "question-answering"]
        card.data.source_datasets = [SOURCE_DATASET]
        card.data.tags = ["mteb", "audio", "text", "reranking"]
        card.data.pretty_name = "GlobeAudio for MTEB"
        card.text = _card_body(summary)
        card.push_to_hub(
            args.repo_id, repo_type="dataset", commit_message="Document the conversion"
        )
        summary["hub_repo"] = args.repo_id
        summary["hub_private"] = private
        summary["hub_revision"] = api.dataset_info(args.repo_id).sha
        print(f"Pushed {args.repo_id}@{summary['hub_revision']}")

    summary["elapsed_seconds"] = time.time() - started
    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / "rows.jsonl").open("w", encoding="utf-8") as file:
        for row in log_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.log_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
