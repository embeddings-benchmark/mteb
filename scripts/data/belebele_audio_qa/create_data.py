"""Convert 2M-Belebele into the MTEB reranking layout for `BelebeleAT2TReranking`.

A query is the recording of one Belebele passage together with the written
question. Its candidates are the four written answer options, ranked through
`top_ranked`, with the correct option as the only relevant document.

Selection rule, applied per language:

1. Every sentence of the passage has at least one non-silent recording.
2. The question is not empty, the gold index is 1 to 4, and the four options
   are non-empty and distinct after trimming and case folding.
3. Keep only the first valid occurrence of a question within its passage.

The passage audio is the first non-silent take of each sentence, resampled to
16 kHz where needed and concatenated in sentence order (speakers can change
between sentences). It is stored as 16-bit mono FLAC. Spoken questions and
answers, the passage transcript and the source metadata are never part of a
query. The transcript is kept in the `metadata` configuration for analysis.

Build one or more languages into a local folder, then push the folder:

    python scripts/data/belebele_audio_qa/create_data.py --languages=eng_Latn --output-dir=build
    python scripts/data/belebele_audio_qa/create_data.py --push --repo-id=<user>/BelebeleAT2TReranking --output-dir=build

Each built language writes `<output-dir>/_logs/<lang>/rows.jsonl` (one line
per source row with its status), `metadata.jsonl` and `audit.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

SOURCE_DATASET = "facebook/2M-Belebele"
SOURCE_REVISION = "1355a3bf763d9b3d3862ad0ce7d157819576fbf4"
LANGUAGES = (
    "afr_Latn amh_Ethi arz_Arab asm_Beng azj_Latn ben_Beng bul_Cyrl cat_Latn "
    "ceb_Latn ces_Latn dan_Latn deu_Latn ell_Grek eng_Latn est_Latn fin_Latn "
    "fra_Latn guj_Gujr hau_Latn heb_Hebr hin_Deva hun_Latn hye_Armn ibo_Latn "
    "ind_Latn isl_Latn ita_Latn jav_Latn jpn_Jpan kat_Geor kaz_Cyrl kea_Latn "
    "khk_Cyrl khm_Khmr kor_Hang lit_Latn lug_Latn luo_Latn lvs_Latn mal_Mlym "
    "mkd_Cyrl mya_Mymr nld_Latn nob_Latn npi_Deva ory_Orya pan_Guru pbt_Arab "
    "pes_Arab pol_Latn por_Latn ron_Latn rus_Cyrl slk_Latn slv_Latn sna_Latn "
    "snd_Arab spa_Latn srp_Cyrl swe_Latn swh_Latn tam_Taml tel_Telu tgk_Cyrl "
    "tgl_Latn tha_Thai tur_Latn urd_Arab vie_Latn wol_Latn xho_Latn yor_Latn "
    "zho_Hans"
).split()
SAMPLE_RATE = 16_000
ANSWER_COLUMNS = tuple(f"mc_answer{i}" for i in range(1, 5))
TEXT_COLUMNS = (
    "link",
    "question_number",
    "flores_passage",
    "flores_sentences",
    "question",
    "correct_answer_num",
    *ANSWER_COLUMNS,
)
QUERIES_PER_SHARD = 150
TABLES = ("queries", "corpus", "qrels", "top_ranked")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_id(text: str) -> str:
    """Content hash of an answer option, so ids carry no position."""
    return _sha(text)[:20]


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _sentence_pcm(recording: Any, query_id: str) -> tuple[Any, int]:
    """Convert a take to the samples that will be stored, keeping its source rate."""
    import numpy as np
    from scipy.signal import resample_poly

    rate = recording["sampling_rate"].as_py()
    samples = recording["wav"].values.to_numpy(zero_copy_only=False).astype(np.float32)
    if (
        not isinstance(rate, int)
        or rate <= 0
        or samples.size == 0
        or not np.isfinite(samples).all()
    ):
        raise ValueError(f"invalid sentence waveform in {query_id}")
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    waveform = np.clip(samples, -1.0, 32767 / 32768)
    return np.rint(waveform * 32768).astype(np.int16), rate


def _passage_audio(segments: Any, query_id: str) -> tuple[bytes, dict[str, Any]] | None:
    """Use the first non-silent take per sentence, or skip the incomplete passage."""
    import numpy as np
    import soundfile as sf

    clips: list[Any] = []
    rates: Counter[int] = Counter()
    sources: Counter[str] = Counter()
    genders: Counter[str] = Counter()
    langs: set[str] = set()
    fallback_sentences = 0
    for sentence_takes in segments.values:
        for index, take in enumerate(sentence_takes.values):
            clip, rate = _sentence_pcm(take["audio"], query_id)
            # Silent Spanish FLEURS takes contain only -1, 0 and 1 in 16-bit PCM.
            if clip.min() < -1 or clip.max() > 1:
                if index:
                    fallback_sentences += 1
                break
        else:
            return None
        clips.append(clip)
        rates[rate] += 1
        sources[take["source"].as_py()] += 1
        genders[str(take["gender"].as_py())] += 1
        langs.add(take["flores_lang"].as_py())
    pcm = np.concatenate(clips)
    buffer = io.BytesIO()
    sf.write(buffer, pcm, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    stored = buffer.getvalue()
    restored, restored_rate = sf.read(io.BytesIO(stored), dtype="int16")
    if restored_rate != SAMPLE_RATE or not np.array_equal(restored, pcm):
        raise ValueError(f"FLAC round trip differs in {query_id}")
    info = {
        "duration_seconds": round(pcm.size / SAMPLE_RATE, 3),
        "num_sentences": len(clips),
        "fallback_sentences": fallback_sentences,
        "source_sampling_rates": dict(sorted(rates.items())),
        "take_sources": dict(sorted(sources.items())),
        "take_genders": dict(sorted(genders.items())),
        "take_languages": sorted(langs),
        "stored_bytes": len(stored),
    }
    return stored, info


def _iter_rows(parquet_path: Path):
    import pyarrow.parquet as pq

    source = pq.ParquetFile(parquet_path)
    for group in range(source.num_row_groups):
        for batch in source.iter_batches(
            row_groups=[group],
            batch_size=4,
            columns=[*TEXT_COLUMNS, "audio_segments"],
            use_threads=False,
        ):
            yield from zip(
                batch.select(TEXT_COLUMNS).to_pylist(),
                batch["audio_segments"],
                strict=True,
            )


def _check_row(row: dict[str, Any], segments: Any) -> str:
    """Return the reason for dropping a source row, or an empty string."""
    sentences = row["flores_sentences"] or []
    if (
        not sentences
        or not segments.is_valid
        or len(segments.values) != len(sentences)
        or any(not s.is_valid or len(s.values) == 0 for s in segments.values)
    ):
        return "passage sentence without recording"
    options = [row[c] or "" for c in ANSWER_COLUMNS]
    if not (row["question"] or "").strip():
        return "empty question"
    if not 1 <= int(row["correct_answer_num"]) <= len(options):
        return "gold index out of range"
    folded = [_fold(o) for o in options]
    if "" in folded:
        return "empty option"
    if len(set(folded)) != len(folded):
        return "duplicate options after trimming and case folding"
    return ""


def _order_key(query_id: str, doc_id: str) -> str:
    return _sha(f"{query_id}\x00{doc_id}")


def _write_shards(rows: list[dict], folder: Path, audio: bool) -> int:
    from datasets import Audio, Dataset

    shard_size = QUERIES_PER_SHARD if audio else max(1, len(rows))
    shards = max(1, math.ceil(len(rows) / shard_size))
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(shards):
        dataset = Dataset.from_list(rows[index * shard_size : (index + 1) * shard_size])
        if audio:
            dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
        dataset.to_parquet(str(folder / f"test-{index:05d}-of-{shards:05d}.parquet"))
    return shards


def build_language(parquet_path: Path, lang: str, output_dir: Path) -> dict[str, Any]:
    """Convert one source Parquet file into the four MTEB tables plus metadata."""
    started = time.time()
    log: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLES}
    documents: dict[str, str] = {}
    passage_audio: dict[str, str] = {}
    seen_questions: set[tuple[str, str]] = set()
    sources: Counter[str] = Counter()
    rates: Counter[int] = Counter()
    for row_index, (row, segments) in enumerate(_iter_rows(parquet_path)):
        query_id = f"{lang}-{row_index:04d}"
        entry = {"query_id": query_id, "source_row": row_index, "link": row["link"]}
        reason = _check_row(row, segments)
        if reason:
            log.append(entry | {"status": "dropped", "reason": reason})
            continue
        passage_id = _sha(row["flores_passage"])[:16]
        key = (passage_id, _fold(row["question"]))
        if key in seen_questions:
            log.append(
                entry
                | {"status": "dropped", "reason": "duplicate question for passage"}
            )
            continue
        audio = _passage_audio(segments, query_id)
        if audio is None:
            log.append(
                entry | {"status": "dropped", "reason": "silent passage sentence"}
            )
            continue
        seen_questions.add(key)
        stored, info = audio
        if info["take_languages"] != [lang]:
            raise ValueError(f"{query_id}: recordings tagged {info['take_languages']}")
        sources.update(info["take_sources"])
        rates.update(info["source_sampling_rates"])
        options = [row[c] for c in ANSWER_COLUMNS]
        gold = options[int(row["correct_answer_num"]) - 1]
        doc_ids = [document_id(option) for option in options]
        for doc_id, option in zip(doc_ids, options, strict=True):
            if documents.setdefault(doc_id, option) != option:
                raise ValueError(f"document id collision for {option!r}")
        ordered = sorted(doc_ids, key=lambda doc_id: _order_key(query_id, doc_id))
        audio_sha = hashlib.sha256(stored).hexdigest()
        if passage_audio.setdefault(passage_id, audio_sha) != audio_sha:
            raise ValueError(f"{query_id}: same passage, different recording")
        tables["queries"].append(
            {
                "id": query_id,
                "text": row["question"],
                "audio": {"bytes": stored, "path": f"{query_id}.flac"},
            }
        )
        tables["qrels"].append(
            {"query-id": query_id, "corpus-id": document_id(gold), "score": 1}
        )
        tables["top_ranked"].append({"query-id": query_id, "corpus-ids": ordered})
        lengths = [len(option) for option in options]
        details = {
            "passage_id": passage_id,
            "audio_sha256": audio_sha,
            "question_number": row["question_number"],
            "gold_source_position": int(row["correct_answer_num"]),
            "gold_rank_in_candidates": ordered.index(document_id(gold)) + 1,
            "gold_in_question": _fold(gold) in _fold(row["question"]),
            "gold_is_longest": len(gold) == max(lengths)
            and lengths.count(max(lengths)) == 1,
        } | {k: v for k, v in info.items() if k != "take_languages"}
        log.append(entry | {"status": "retained", "reason": ""} | details)
        metadata.append(
            {
                "query-id": query_id,
                "subset": lang,
                "source_row": row_index,
                "link": row["link"],
                "passage": row["flores_passage"],
                "question": row["question"],
                "options": options,
                "answer": gold,
                "duration_seconds": info["duration_seconds"],
                "num_sentences": info["num_sentences"],
                "fleurs_takes": info["take_sources"].get("fleurs", 0),
                "meta_takes": info["take_sources"].get("meta", 0),
                "passage_id": passage_id,
                "audio_sha256": audio_sha,
            }
        )
    tables["corpus"] = [{"id": k, "text": documents[k]} for k in sorted(documents)]

    shards = {
        name: _write_shards(
            tables[name], output_dir / f"{lang}-{name}", audio=name == "queries"
        )
        for name in TABLES
    }
    retained = [e for e in log if e["status"] == "retained"]
    durations = sorted(e["duration_seconds"] for e in retained)
    unique = {e["passage_id"]: e["duration_seconds"] for e in retained}
    audit = {
        "subset": lang,
        "source_dataset": SOURCE_DATASET,
        "source_revision": SOURCE_REVISION,
        "source_rows": len(log),
        "retained": len(retained),
        "dropped_by_reason": dict(Counter(e["reason"] for e in log if e["reason"])),
        "passages": len(unique),
        "queries_with_fallback": sum(e["fallback_sentences"] > 0 for e in retained),
        "documents": len(documents),
        "selected_take_sources": dict(sources),
        "selected_take_sampling_rates": {str(k): v for k, v in sorted(rates.items())},
        "audio_hours": round(sum(durations) / 3600, 3),
        "unique_passage_audio_hours": round(sum(unique.values()) / 3600, 3),
        "duration_seconds": {
            "min": durations[0],
            "median": durations[len(durations) // 2],
            "max": durations[-1],
        },
        "stored_audio_gb": round(sum(e["stored_bytes"] for e in retained) / 1e9, 3),
        "gold_in_question": sum(e["gold_in_question"] for e in retained),
        "gold_is_longest": sum(e["gold_is_longest"] for e in retained),
        "gold_rank_in_candidates": dict(
            sorted(Counter(e["gold_rank_in_candidates"] for e in retained).items())
        ),
        "shards": shards,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    log_dir = output_dir / "_logs" / lang
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for entry in log:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    (log_dir / "metadata.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metadata),
        encoding="utf-8",
    )
    (log_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def _card(audits: list[dict[str, Any]]) -> str:
    # A rebuild can change the shard count. Exclude shards from older builds.
    configs = {
        f"{a['subset']}-{name}": a["shards"][name] for a in audits for name in TABLES
    }
    configs["metadata"] = 1
    yaml_configs = "\n".join(
        f"- config_name: {name}\n  data_files:\n  - split: test\n    path: {name}/test-*-of-{count:05d}.parquet"
        for name, count in configs.items()
    )
    rows = "\n".join(
        f"| `{a['subset']}` | {a['source_rows']} | {a['retained']} | {a['passages']} | "
        f"{a['audio_hours']:.2f} | {a['selected_take_sources'].get('fleurs', 0)} | "
        f"{a['selected_take_sources'].get('meta', 0)} |"
        for a in audits
    )
    total = sum(a["retained"] for a in audits)
    return f"""---
license: cc-by-sa-4.0
pretty_name: 2M-Belebele listening comprehension for MTEB
task_categories:
- audio-text-to-text
- question-answering
source_datasets:
- {SOURCE_DATASET}
tags:
- mteb
- audio
- reranking
configs:
{yaml_configs}
---

# 2M-Belebele listening comprehension for MTEB

A deterministic MTEB conversion of
[`{SOURCE_DATASET}`](https://huggingface.co/datasets/{SOURCE_DATASET}/tree/{SOURCE_REVISION})
at revision `{SOURCE_REVISION}` ([paper](https://aclanthology.org/2025.findings-acl.569/)),
used by the MTEB task `BelebeleAT2TReranking`.

A query is the recording of one Belebele passage plus the written question in
the same language. The candidates are the four written answer options of that
question (`<lang>-top_ranked`), and the correct option is the only relevant
document (`<lang>-qrels`). Top 1 accuracy is multiple choice accuracy, and
chance is 25%. {len(audits)} languages, {total:,} queries.

## Build rule

The script is `scripts/data/belebele_audio_qa/create_data.py` in the MTEB
repository. Each question must be non-empty and have four distinct, non-empty
options and a valid answer index. Within a passage we keep the first valid
occurrence of each question. We compare questions and options after case
folding and normalizing whitespace.

For each sentence we use the first take with a peak magnitude above one
16-bit PCM unit after resampling to 16 kHz. If any sentence has no such
take, we exclude the passage. The selected takes are concatenated in order
and stored as 16-bit mono FLAC. Speakers can change between sentences. Spoken
questions and answers are not used. Candidate order is a hash of the query and option
ids, so it carries no information about the answer. The `metadata`
configuration has one row per query with the passage transcript, options,
answer, duration and recording sources, for analysis only.

| Subset | Source rows | Queries | Passages | Audio hours | FLEURS takes | Meta takes |
|---|---|---|---|---|---|---|
{rows}

## Licence and attribution

This conversion is released under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the licence of
2M-Belebele. It adapts:

- 2M-Belebele by Costa-jussà et al. (Meta), CC BY-SA 4.0, which provides the
  new recordings (`meta` takes) and the alignment.
- [FLEURS](https://huggingface.co/datasets/google/fleurs) by Conneau et al.
  (2022), CC BY 4.0, the source of the `fleurs` takes.
- [FLORES-200](https://github.com/facebookresearch/flores) passages and
  [Belebele](https://huggingface.co/datasets/facebook/belebele) questions and
  answers, both CC BY-SA 4.0.

Every selected recording is tagged `fleurs` or `meta` in the source, and the
counts per language are in the table above.

## Citation

```bibtex
@inproceedings{{costa-jussa_2m-belebele_2025,
  author = {{Costa-jussà, Marta R. and Yu, Bokai and Andrews, Pierre and Alastruey, Belen and Camgoz, Necati Cihan and Chuang, Joe and Maillard, Jean and Ropers, Christophe and Turkatenko, Arina and Wood, Carleigh}},
  booktitle = {{Findings of the Association for Computational Linguistics: ACL 2025}},
  doi = {{10.18653/v1/2025.findings-acl.569}},
  pages = {{10893--10904}},
  title = {{2{{M}}-{{BELEBELE}}: Highly Multilingual Speech and {{A}}merican {{S}}ign {{L}}anguage Comprehension Dataset}},
  year = {{2025}},
}}
```
"""


def write_card_and_metadata(output_dir: Path) -> dict[str, Any]:
    """Write the `metadata` configuration and the card for all built languages."""
    from datasets import Dataset

    audits = [
        json.loads((output_dir / "_logs" / lang / "audit.json").read_text())
        for lang in LANGUAGES
        if (output_dir / "_logs" / lang / "audit.json").exists()
    ]
    rows = [
        json.loads(line)
        for audit in audits
        for line in (output_dir / "_logs" / audit["subset"] / "metadata.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    (output_dir / "metadata").mkdir(exist_ok=True)
    Dataset.from_list(rows).to_parquet(
        str(output_dir / "metadata" / "test-00000-of-00001.parquet")
    )
    (output_dir / "README.md").write_text(_card(audits), encoding="utf-8")
    return {
        "languages": len(audits),
        "queries": sum(a["retained"] for a in audits),
        "audio_hours": round(sum(a["audio_hours"] for a in audits), 2),
        "stored_audio_gb": round(sum(a["stored_audio_gb"] for a in audits), 2),
        "subsets": {a["subset"]: a for a in audits},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", default=",".join(LANGUAGES))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, help="Folder with <lang>.parquet")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--repo-id")
    args = parser.parse_args()

    if args.push:
        from huggingface_hub import HfApi

        summary = write_card_and_metadata(args.output_dir)
        api = HfApi()
        api.create_repo(args.repo_id, repo_type="dataset", private=False, exist_ok=True)
        api.upload_large_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=args.output_dir,
            ignore_patterns=["_logs/**"],
        )
        summary["revision"] = api.dataset_info(args.repo_id).sha
        print(json.dumps({k: v for k, v in summary.items() if k != "subsets"}))
        return

    from huggingface_hub import hf_hub_download

    for lang in args.languages.split(","):
        if args.source_dir is not None:
            parquet = args.source_dir / f"{lang}.parquet"
        else:
            parquet = Path(
                hf_hub_download(
                    SOURCE_DATASET,
                    f"data/lang={lang}/{lang}.parquet",
                    repo_type="dataset",
                    revision=SOURCE_REVISION,
                )
            )
        print(json.dumps(build_language(parquet, lang, args.output_dir)))


if __name__ == "__main__":
    main()
