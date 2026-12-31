#!/usr/bin/env python3
"""Build the Afri-MCQA question answering retrieval tasks for MTEB.

Source is [Afri-MCQA](https://aclanthology.org/2026.acl-long.1869/), culturally grounded
multiple choice questions about photographs in 16 African languages. Native speakers
also recorded every question aloud, in their own language and, for most languages, in
English, so the spoken question is a real human recording rather than text-to-speech.

One dataset serves three tasks, each scored as retrieval over a pooled corpus:

* `<lang>` subsets: each question once, with its photograph, its written native
  question and, where recorded, its native recording. The corpus pools every distinct
  native answer option of the language. The written task uses photo + text, the
  spoken task photo + recording; each task drops the column it does not use.
* `<lang>_eng` subsets: the same questions spoken in English by the same speakers, with
  the English options pooled as the corpus. Sesotho and Zulu recorded no English.

A question's relevant document is its correct option, and `<subset>-top_ranked` lists
the question's own options (its answer and its distractors, shuffled), so each question is
ranked against its own four candidates, as in the source's multiple choice setup.

Only `dev` has an answer key: the `test` configs ship the options pre-shuffled with no
label. Rows missing their photograph, question, answer or distractors, or listing their
answer among their own distractors, are dropped, as are rows without the recording a
subset needs. The same question asked twice about the same photograph is kept once.
Recordings are kept as the source ships them, and so are RGB photographs. Other photographs
(transparent, grayscale or palette) are converted to RGB, with transparency on white.

Each subset is published in the standard retrieval layout: `<subset>-queries`,
`<subset>-corpus`, `<subset>-qrels` and `<subset>-top_ranked`.

Examples:
  # Build locally.
  uv run python scripts/data/afri_mcqa_multiple_choice/create_data.py --stage build

  # Build and publish.
  uv run python scripts/data/afri_mcqa_multiple_choice/create_data.py --stage all --push
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Audio, Dataset, Image
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image as PILImage
from PIL import ImageOps

_SOURCE_REPO = "Atnafu/Afri-MCQA"
_SOURCE_REV = "8b8c53df57b0c2cf9d9798c53515ba1dd14df669"
_TARGET = "mteb/AfriMCQA-multiple-choice"
_LICENSE = "cc-by-nc-4.0"
_SPLIT = "dev"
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

_NATIVE = (
    "native_question",
    "native_audio_question",
    "correct_native",
    ["wrong_native_o1", "wrong_native_o2", "wrong_native_o3"],
)
_ENG = (
    "eng_question",
    "eng_audio_question",
    "correct_en",
    ["wrong_en_o1", "wrong_en_o2", "wrong_en_o3"],
)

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


def _to_rgb(data: bytes) -> bytes:
    """Return RGB images unchanged, others as an RGB PNG with transparency on white."""
    image = PILImage.open(io.BytesIO(data))
    if image.mode == "RGB":
        return data
    image = ImageOps.exif_transpose(image).convert("RGBA")
    white = PILImage.new("RGBA", image.size, "white")
    out = io.BytesIO()
    PILImage.alpha_composite(white, image).convert("RGB").save(out, format="PNG")
    return out.getvalue()


def _read(name: str) -> list[dict]:
    """Read only the needed columns, so the option recordings are never downloaded."""
    cols = {"image"}
    for q, a, c, w in (_NATIVE, _ENG):
        cols |= {q, a, c, *w}
    path = (
        f"datasets/{_SOURCE_REPO}@{_SOURCE_REV}/{name}_dev/dev-00000-of-00001.parquet"
    )
    with HfFileSystem().open(path, "rb") as fh:
        return pq.ParquetFile(fh).read(columns=sorted(cols)).to_pylist()


def _items(source: list[dict], fields: tuple, need_audio: bool) -> list[dict]:
    """Scorable, deduplicated questions for one set of columns."""
    q_col, a_col, c_col, w_cols = fields
    items, seen = [], set()
    for r in source:
        image, audio = _blob(r["image"]), _blob(r[a_col])
        question, correct = _clean(r[q_col]), _clean(r[c_col])
        wrong = [x for x in (_clean(r[w]) for w in w_cols) if x]
        if not (image and question and correct and wrong) or correct in wrong:
            continue
        if need_audio and not audio:
            continue
        key = (question, hashlib.md5(image).hexdigest())
        if key in seen:
            continue
        seen.add(key)
        # Sort first, so that the order before the shuffle does not depend on the answer.
        options = sorted([correct, *wrong])
        random.Random(question).shuffle(options)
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


def _write(
    out: Path, subset: str, items: list[dict], with_text: bool, media: bool = True
) -> dict:
    """Write one subset: queries, a corpus of distinct options, qrels and top_ranked.

    With `media=False` the queries file (photographs and recordings) is not written,
    which is enough to rebuild the small files of an already published subset.
    """
    doc_of: dict[str, str] = {}
    for it in items:
        for option in it["options"]:
            doc_of.setdefault(option, f"{subset}-d{len(doc_of)}")
    queries, qrels, top_ranked = [], [], []
    for i, it in enumerate(items):
        qid = f"{subset}-q{i}"
        top_ranked.append(
            {"query-id": qid, "corpus-ids": [doc_of[o] for o in it["options"]]}
        )
        row = {
            "id": qid,
            "image": {"bytes": _to_rgb(it["image"]), "path": None},
            "audio": {"bytes": it["audio"], "path": None} if it["audio"] else None,
        }
        if with_text:
            row["text"] = it["question"]
        queries.append(row)
        qrels.append({"query-id": qid, "corpus-id": doc_of[it["answer"]], "score": 1})

    if media:
        q = Dataset.from_list(queries).cast_column("image", Image())
        q = q.cast_column("audio", Audio())
        q.to_parquet(str(out / f"{subset}-queries.parquet"))
    corpus = [{"id": d, "text": t} for t, d in doc_of.items()]
    Dataset.from_list(corpus).to_parquet(str(out / f"{subset}-corpus.parquet"))
    Dataset.from_list(qrels).to_parquet(str(out / f"{subset}-qrels.parquet"))
    Dataset.from_list(top_ranked).to_parquet(str(out / f"{subset}-top_ranked.parquet"))
    return {
        "queries": len(queries),
        "with_audio": sum(it["audio"] is not None for it in items),
        "corpus": len(corpus),
    }


def stage_build(work: Path, media: bool = True) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    for name, code in _LANGS.items():
        if (work / f"{code}-qrels.parquet").exists():
            counts.update(json.loads((work / f"{code}.json").read_text()))
            continue
        source = _read(name)
        done = {}
        native = _items(source, _NATIVE, need_audio=False)
        if len(native) >= _MIN_ROWS:
            done[code] = _write(work, code, native, with_text=True, media=media)
        eng = _items(source, _ENG, need_audio=True)
        if len(eng) >= _MIN_ROWS:
            done[f"{code}_eng"] = _write(
                work, f"{code}_eng", eng, with_text=False, media=media
            )
        (work / f"{code}.json").write_text(json.dumps(done))
        counts.update(done)
        print(f"  {code}: {done}", flush=True)
    (work / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def _card(subsets: list[str]) -> str:
    langs = sorted({s.split("_")[0] for s in subsets} | {"eng"})
    lines = [
        "---",
        f"license: {_LICENSE}",
        "task_categories:",
        "  - visual-question-answering",
        "language:",
        *[f"  - {c}" for c in langs],
        "tags:",
        "  - mteb",
        "configs:",
    ]
    for s in subsets:
        for part in ("queries", "corpus", "qrels", "top_ranked"):
            lines += [
                f"  - config_name: {s}-{part}",
                "    data_files:",
                f"      - split: {_SPLIT}",
                f"        path: {s}-{part}.parquet",
            ]
    lines += [
        "---",
        "",
        "# Afri-MCQA question answering retrieval (MTEB)",
        "",
        "Culturally grounded multiple choice questions about photographs. `<lang>`",
        "subsets hold each question with its photograph, written native question and,",
        "where recorded, native recording; the corpus pools the language's answer",
        "options. `<lang>_eng` subsets hold the English recordings with the English",
        "options. A question's relevant document is its correct option, and",
        "`<subset>-top_ranked` lists the question's own four options. All photographs are RGB.",
        "",
        f"Built from `{_SOURCE_REPO}` at revision `{_SOURCE_REV[:7]}`, {_LICENSE}, from",
        "the official `dev` split, the only one where the correct answer is labelled.",
        "",
        "Built by `scripts/data/afri_mcqa_multiple_choice/create_data.py` in the MTEB repo.",
    ]
    return "\n".join(lines) + "\n"


def stage_push(work: Path, only_small: bool = False) -> None:
    api = HfApi()
    subsets = sorted(
        p.name[: -len("-qrels.parquet")] for p in work.glob("*-qrels.parquet")
    )
    (work / "README.md").write_text(_card(subsets), encoding="utf-8")
    api.create_repo(_TARGET, repo_type="dataset", exist_ok=True)
    if only_small:
        api.upload_folder(
            folder_path=str(work),
            repo_id=_TARGET,
            repo_type="dataset",
            allow_patterns=[
                "*-corpus.parquet",
                "*-qrels.parquet",
                "*-top_ranked.parquet",
                "README.md",
            ],
            commit_message="Update corpus, qrels and top_ranked",
        )
    else:
        api.upload_folder(
            folder_path=str(work),
            repo_id=_TARGET,
            repo_type="dataset",
            allow_patterns=["*.parquet", "README.md"],
            delete_patterns=["*.parquet"],
            commit_message="One dataset for all tasks, pooled answer corpus",
        )
    print(f"pushed {_TARGET}: {len(subsets)} subsets", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["build", "push", "all"], default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("afri_mcqa_work"))
    parser.add_argument("--push", action="store_true")
    parser.add_argument(
        "--no-media",
        action="store_true",
        help="rebuild only corpus, qrels and top_ranked of a published dataset",
    )
    args = parser.parse_args()

    print(f"source: {_SOURCE_REPO}@{_SOURCE_REV[:7]} (license {_LICENSE})")
    if args.stage in ("build", "all"):
        stage_build(args.work_dir, media=not args.no_media)
    if args.stage == "push" or (args.push and args.stage == "all"):
        stage_push(args.work_dir, only_small=args.no_media)


if __name__ == "__main__":
    main()
