#!/usr/bin/env python3
"""Build the Afri-MCQA multiple choice tasks for MTEB.

Source is [Afri-MCQA](https://aclanthology.org/2026.acl-long.1869/), culturally grounded
multiple choice questions about photographs in 16 African languages. Native speakers
also recorded every question aloud, in their own language and, for most languages, in
English, so the spoken question is a real human recording rather than text-to-speech.

Three tasks are built from one read of each language's `dev` config:

* `text`: photograph + written native question, native options (it2t).
* `native`: photograph + native recording, native options (ia2t). The written question
  is left out, so the model has to understand the speech.
* `eng`: photograph + English recording, English options (ia2t). Sesotho and Zulu
  recorded no English, so this task covers 14 languages.

Only `dev` has an answer key: the `test` configs ship the options pre-shuffled with no
label. The source lists the correct option first, so options are shuffled by a hash of
the question, which fixes the order across rebuilds. Rows missing what a task needs
(photograph, question, recording, answer, distractors) or listing their answer among
their own distractors are dropped from that task. The same question asked twice about
the same photograph is kept once; the same question about different photographs is a
different item and is kept. Photographs and recordings are kept as the source ships
them.

Each task is published in the standard retrieval layout, one set of configs per
language: `<lang>-queries`, `<lang>-corpus` (each question's options as its own
documents), `<lang>-qrels` and `<lang>-top_ranked`, which scopes every question to its
own four options.

Examples:
  # Build the three tasks locally.
  uv run python scripts/data/afri_mcqa_multiple_choice/create_data.py --stage build

  # Build and publish.
  uv run python scripts/data/afri_mcqa_multiple_choice/create_data.py --stage all --push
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
_LICENSE = "cc-by-nc-4.0"
_SPLIT = "dev"
_MIN_ROWS = 20

_TARGETS = {
    "text": "vnahata/AfriMCQA-multiple-choice",
    "native": "vnahata/AfriMCQA-spoken-multiple-choice",
    "eng": "vnahata/AfriMCQA-spoken-eng-multiple-choice",
}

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

# task -> (written question, recording or None, correct option, distractors)
_TASKS = {
    "text": (
        "native_question",
        None,
        "correct_native",
        ["wrong_native_o1", "wrong_native_o2", "wrong_native_o3"],
    ),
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

_DESCRIPTIONS = {
    "text": "a photograph and a written question in the native language",
    "native": "a photograph and the question spoken in the native language",
    "eng": "a photograph and the question spoken in English by the same speakers",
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


def _read(name: str) -> list[dict]:
    """Read only the needed columns, so the option recordings are never downloaded."""
    cols = ["image"]
    for q, a, c, w in _TASKS.values():
        cols += [q, c, *w] + ([a] if a else [])
    path = (
        f"datasets/{_SOURCE_REPO}@{_SOURCE_REV}/{name}_dev/dev-00000-of-00001.parquet"
    )
    with HfFileSystem().open(path, "rb") as fh:
        return pq.ParquetFile(fh).read(columns=sorted(set(cols))).to_pylist()


def _items(source: list[dict], task: str) -> list[dict]:
    """Scorable, deduplicated items of one task, options shuffled by question hash."""
    q_col, a_col, c_col, w_cols = _TASKS[task]
    items, seen = [], set()
    for r in source:
        image = _blob(r["image"])
        audio = _blob(r[a_col]) if a_col else None
        question, correct = _clean(r[q_col]), _clean(r[c_col])
        wrong = [x for x in (_clean(r[w]) for w in w_cols) if x]
        if not (image and question and correct and wrong) or correct in wrong:
            continue
        if a_col and not audio:
            continue
        key = (question, hashlib.md5(image).hexdigest())
        if key in seen:
            continue
        seen.add(key)
        options = [correct, *wrong]
        digest = hashlib.md5(question.encode("utf-8")).digest()
        options.sort(key=lambda o: hashlib.md5(digest + o.encode("utf-8")).digest())
        items.append(
            {
                "image": image,
                "audio": audio,
                "question": question,
                "options": options,
                "answer": correct,
            }
        )
    return items


def _write(out: Path, code: str, task: str, items: list[dict]) -> None:
    queries, corpus, qrels, top_ranked = [], [], [], []
    for i, it in enumerate(items):
        qid = f"{code}-q{i}"
        query = {"id": qid, "image": {"bytes": it["image"], "path": None}}
        if task == "text":
            query["text"] = it["question"]
        else:
            query["audio"] = {"bytes": it["audio"], "path": None}
        queries.append(query)
        ids = []
        for j, option in enumerate(it["options"]):
            doc_id = f"{qid}-o{j}"
            corpus.append({"id": doc_id, "text": option})
            ids.append(doc_id)
            if option == it["answer"]:
                qrels.append({"query-id": qid, "corpus-id": doc_id, "score": 1})
        top_ranked.append({"query-id": qid, "corpus-ids": ids})

    q = Dataset.from_list(queries).cast_column("image", Image())
    if task != "text":
        q = q.cast_column("audio", Audio())
    q.to_parquet(str(out / f"{code}-queries.parquet"))
    Dataset.from_list(corpus).to_parquet(str(out / f"{code}-corpus.parquet"))
    Dataset.from_list(qrels).to_parquet(str(out / f"{code}-qrels.parquet"))
    Dataset.from_list(top_ranked).to_parquet(str(out / f"{code}-top_ranked.parquet"))


def stage_build(work: Path) -> dict:
    counts: dict[str, dict[str, int]] = {t: {} for t in _TASKS}
    for t in _TASKS:
        (work / t).mkdir(parents=True, exist_ok=True)

    for name, code in _LANGS.items():
        if all((work / t / f"{code}-qrels.parquet").exists() for t in _TASKS):
            for t in _TASKS:
                counts[t][code] = pq.read_metadata(
                    work / t / f"{code}-qrels.parquet"
                ).num_rows
            continue
        source = _read(name)
        for t in _TASKS:
            items = _items(source, t)
            if len(items) < _MIN_ROWS:
                print(f"  {t}/{code}: skipped, {len(items)} questions", flush=True)
                continue
            _write(work / t, code, t, items)
            counts[t][code] = len(items)
        print(
            f"  {code}: " + ", ".join(f"{t} {counts[t].get(code, 0)}" for t in _TASKS)
        )

    (work / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def _card(task: str, codes: list[str]) -> str:
    lines = [
        "---",
        f"license: {_LICENSE}",
        "task_categories:",
        "  - visual-question-answering",
        "language:",
        *[f"  - {c}" for c in sorted({*codes, "eng"} if task == "eng" else codes)],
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
        "# Afri-MCQA multiple choice (MTEB)",
        "",
        f"Culturally grounded multiple choice questions about photographs. The query is "
        f"{_DESCRIPTIONS[task]}; the documents are each question's own answer options, "
        "scoped to it by `top_ranked`.",
        "",
        f"Built from `{_SOURCE_REPO}` at revision `{_SOURCE_REV[:7]}`, {_LICENSE}, from",
        "the official `dev` split, the only one where the correct answer is labelled.",
        "",
        "Built by `scripts/data/afri_mcqa_multiple_choice/create_data.py` in the MTEB repo.",
    ]
    return "\n".join(lines) + "\n"


def stage_push(work: Path) -> None:
    api = HfApi()
    for task, repo in _TARGETS.items():
        folder = work / task
        codes = sorted(p.name.split("-")[0] for p in folder.glob("*-qrels.parquet"))
        (folder / "README.md").write_text(_card(task, codes), encoding="utf-8")
        api.create_repo(repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo,
            repo_type="dataset",
            delete_patterns=["*.parquet"],
            commit_message="Standard retrieval layout",
        )
        print(f"pushed {repo}: {len(codes)} languages", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["build", "push", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("afri_mcqa_work"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    print(f"source: {_SOURCE_REPO}@{_SOURCE_REV[:7]} (license {_LICENSE})")
    if args.stage in ("build", "all"):
        stage_build(args.work_dir)
    if args.stage == "push" or (args.push and args.stage == "all"):
        stage_push(args.work_dir)


if __name__ == "__main__":
    main()
