#!/usr/bin/env python3
"""Build the Afri-MCQA spoken question multiple choice tasks for MTEB.

Source is [Afri-MCQA](https://arxiv.org/abs/2601.05699), culturally grounded multiple
choice questions about photographs in 16 African languages. Alongside the written
question, native speakers recorded every question aloud, once in their own language and,
for most languages, once in English. That makes it one of very few image QA sets where
the spoken question is a real human recording rather than text-to-speech, so it fits the
image + spoken question -> answer direction directly: the query is the photograph plus
the recording, and the target is the correct option among that question's own four.

The written question is deliberately left out of the query. With it the task is the
`it2t` multiple choice task already built from the same rows; without it the model has
to understand the speech.

Each language is one config holding two variants side by side, so every photograph is
stored once:

* `native_*` columns: the question spoken in the native language, native options.
* `eng_*` columns: the same question spoken in English by the same speakers, English
  options. Not every language recorded English, so these are empty where it is missing.

As in the `it2t` build, only the `dev` split has an answer key (the `test` configs ship
the options pre-shuffled with no label), the source lists the correct option first so
options are shuffled by a hash of the question, and rows missing their photograph,
recording, answer or distractors, or listing their answer among their own distractors,
are dropped from that variant; a row is kept if either variant survives. Photographs
and recordings are kept exactly as the source ships them.

Examples:
  # Build the reshaped tables locally.
  uv run python scripts/data/afri_mcqa_spoken_multiple_choice/create_data.py --stage build

  # Build and publish.
  uv run python scripts/data/afri_mcqa_spoken_multiple_choice/create_data.py --stage all --push
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Audio, Dataset, Image
from huggingface_hub import HfApi, HfFileSystem

_SOURCE_REPO = "Atnafu/Afri-MCQA"
_SOURCE_REV = "8b8c53df57b0c2cf9d9798c53515ba1dd14df669"
_TARGET = "vnahata/AfriMCQA-spoken-multiple-choice"
_LICENSE = "cc-by-nc-4.0"
_MIN_ROWS = 20

_LANGS = {
    "Akan_Twi": "twi",
    "Amharic": "amh",
    "Chichewa": "nya",
    "Hausa": "hau",
    "Igbo": "ibo",
    "Kikuyu": "kik",
    "Kinyarwanda": "kin",
    "Lingala": "lin",
    "Luganda": "lug",
    "Oromo": "orm",
    "Sesotho": "sot",
    "Setswana": "tsn",
    "Somali": "som",
    "Tigrinya": "tir",
    "Yoruba": "yor",
    "Zulu": "zul",
}

# variant -> (written question, recording, correct option, distractors)
_VARIANTS = {
    "native": (
        "native_question",
        "native_audio_question",
        "correct_native",
        ["wrong_native_o1", "wrong_native_o2", "wrong_native_o3"],
    ),
    "eng": (
        "eng_question",
        "eng_audio_question",
        "correct_en",
        ["wrong_en_o1", "wrong_en_o2", "wrong_en_o3"],
    ),
}

# A few cells survive the source's export as the string a null becomes rather than as
# an empty cell, so they have to be caught by value and not just by emptiness.
_NULLISH = {"", "nan", "none", "null", "n/a", "na"}


def _clean(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    return "" if text.casefold() in _NULLISH else text


def _blob(cell: object) -> bytes | None:
    return cell.get("bytes") if isinstance(cell, dict) else None


def _read(name: str, columns: list[str]) -> list[dict]:
    """Read only the needed columns, so the option recordings are never downloaded."""
    path = (
        f"datasets/{_SOURCE_REPO}@{_SOURCE_REV}/{name}_dev/dev-00000-of-00001.parquet"
    )
    with HfFileSystem().open(path, "rb") as fh:
        return pq.ParquetFile(fh).read(columns=columns).to_pylist()


def _variant(r: dict, variant: str) -> dict | None:
    """Return one variant of a row, or None when it cannot be scored."""
    q_col, a_col, c_col, w_cols = _VARIANTS[variant]
    audio = _blob(r[a_col])
    question, correct = _clean(r[q_col]), _clean(r[c_col])
    wrong = [x for x in (_clean(r[w]) for w in w_cols) if x]
    # Unscorable or ambiguous: no recording or answer, no distractor, or the answer
    # listed among its own distractors.
    if not (audio and question and correct and wrong) or correct in wrong:
        return None
    # The source always lists the answer first, so the options are shuffled by a hash
    # of the question, which keeps the order fixed across rebuilds.
    options = [correct, *wrong]
    digest = hashlib.md5(question.encode("utf-8")).digest()
    options.sort(key=lambda o: hashlib.md5(digest + o.encode("utf-8")).digest())
    return {
        f"{variant}_audio": {"bytes": audio, "path": None},
        f"{variant}_transcript": question,
        f"{variant}_candidates": options,
        f"{variant}_answer": correct,
    }


def stage_build(work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    cols = ["ID", "image"]
    for q, a, c, w in _VARIANTS.values():
        cols += [q, a, c, *w]

    for name, code in _LANGS.items():
        out = work / f"{code}.parquet"
        if out.exists():
            done = pq.read_table(out, columns=["native_answer", "eng_answer"])
            counts[code] = {
                v: done.num_rows - done[f"{v}_answer"].null_count for v in _VARIANTS
            }
            continue

        rows, seen = [], set()
        for r in _read(name, cols):
            image = _blob(r["image"])
            if not image:
                continue
            parts = {v: _variant(r, v) for v in _VARIANTS}
            if not any(parts.values()):
                continue
            # The same question about the same photograph twice is a repeat.
            key = (_clean(r["native_question"]), hashlib.md5(image).hexdigest())
            if key in seen:
                continue
            seen.add(key)
            row = {
                "id": f"{code}-q-{len(rows)}",
                "source_id": r["ID"],
                "image": {"bytes": image, "path": None},
            }
            for v, part in parts.items():
                row |= part or {
                    f"{v}_audio": None,
                    f"{v}_transcript": None,
                    f"{v}_candidates": None,
                    f"{v}_answer": None,
                }
            rows.append(row)

        n = {v: sum(r[f"{v}_answer"] is not None for r in rows) for v in _VARIANTS}
        if max(n.values()) < _MIN_ROWS:
            print(f"  {code}: skipped, {n}", flush=True)
            continue
        ds = Dataset.from_list(rows).cast_column("image", Image())
        for v in _VARIANTS:
            ds = ds.cast_column(f"{v}_audio", Audio())
        ds.to_parquet(str(out))
        counts[code] = n
        print(f"  {code}: {n}", flush=True)

    (work / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("built", json.dumps(counts))
    return counts


def _card(configs: list[str]) -> str:
    lines = [
        "---",
        f"license: {_LICENSE}",
        "task_categories:",
        "  - visual-question-answering",
        "language:",
        *[f"  - {c}" for c in sorted({*configs, "eng"})],
        "tags:",
        "  - mteb",
        "  - multilingual",
        "  - speech",
        "configs:",
    ]
    for c in configs:
        lines += [
            f"  - config_name: {c}",
            "    data_files:",
            "      - split: dev",
            f"        path: {c}.parquet",
        ]
    lines += [
        "---",
        "",
        "# Afri-MCQA spoken question multiple choice (MTEB)",
        "",
        "Culturally grounded multiple choice questions about photographs in 16 African",
        "languages, with the question as a human recording. Each language config holds",
        "the question spoken in the native language with native options (`native_*`)",
        "and, where the speakers recorded it, the same question spoken in English with",
        "English options (`eng_*`, empty otherwise). `*_transcript` is the written",
        "question, kept for reference and not meant to be part of the query.",
        "",
        f"Built from `{_SOURCE_REPO}` at revision `{_SOURCE_REV[:7]}`, {_LICENSE}, using",
        "the official `dev` split, the only one where the correct answer is labelled.",
        "",
        "Built by `scripts/data/afri_mcqa_spoken_multiple_choice/create_data.py` in the",
        "MTEB repo.",
    ]
    return "\n".join(lines) + "\n"


def stage_push(work: Path) -> None:
    api = HfApi()
    api.create_repo(_TARGET, repo_type="dataset", exist_ok=True)
    configs = sorted(p.stem for p in work.glob("*.parquet"))
    for c in configs:
        api.upload_file(
            path_or_fileobj=str(work / f"{c}.parquet"),
            path_in_repo=f"{c}.parquet",
            repo_id=_TARGET,
            repo_type="dataset",
        )
        print(f"  pushed {c}", flush=True)
    api.upload_file(
        path_or_fileobj=io.BytesIO(_card(configs).encode()),
        path_in_repo="README.md",
        repo_id=_TARGET,
        repo_type="dataset",
    )
    print(f"pushed {_TARGET}: {len(configs)} configs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["build", "push", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("afri_spoken_work"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    print(f"source: {_SOURCE_REPO}@{_SOURCE_REV[:7]} (license {_LICENSE})")
    if args.stage in ("build", "all"):
        stage_build(args.work_dir)
    if args.stage == "push" or (args.push and args.stage == "all"):
        stage_push(args.work_dir)


if __name__ == "__main__":
    main()
