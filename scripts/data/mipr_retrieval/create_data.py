"""Build MIPRIT2ITRetrieval from MIPR (Multimodal Intent-to-Product Retrieval).

Source
------
``leequeue/MIPR`` (Apache-2.0), Li et al., "MIPR: A Benchmark for Reasoning-Intensive
Multimodal Intent-to-Product Retrieval with Multi-Category Solutions",
arXiv:2611.22509. The source repository holds three JSON Lines tables and the
images as loose files:

  data/mipr_query.jsonl        idx, query, image_url        3,522 queries
  data/mipr_corpus.jsonl       item_id, title, pict_url,
                               treecate_full_path           30,731 products
  data/mipr_annotation.jsonl   idx, items[item_id,
                               final_grade]                 447,809 judgments
  data/images/query_images/    3,013 files (some queries share an image)
  data/images/product_images/  30,731 files in part1..part4

Construction
------------
Nothing is filtered, subsampled or re-ranked. The tables are reshaped into the
MTEB retrieval format:

  queries  id = ``idx``,     image = query photo,   text = ``query`` (the question)
  corpus   id = ``item_id``, image = product photo, text = ``title``,
           category = ``treecate_full_path``
  qrels    one row per relevant (query, product) pair: query-id, corpus-id, score

The image column comes before the text column on purpose. MTEB hands the columns
to a model in this order, and models that build one sequence from both, such as
Qwen3-VL-Embedding, are evaluated in the paper with the image first.

Relevance scores follow the gains the paper uses for nDCG (Section 4.1 and the
caption of Table 3): 2 for L1 (optimal), 1 for L2 (suboptimal) and 0 for every
other product. Only the L1 and L2 judgments are written to the qrels. The judged
negatives N1 (constraint-violating), N2 (related non-solution) and N3
(irrelevant) have a gain of 0, the same as an unjudged pair, so leaving them out
does not change any score.

Images
------
Images that decode as single-frame RGB JPEG, PNG or WebP keep their original
bytes. Everything else (palette, RGBA, grayscale or CMYK images, animations and
multi-picture files) is decoded, reduced to its first frame, converted to RGB
and stored as PNG. RGBA images are pasted onto a white background first, which
is what the reference evaluation code of the paper does (``qwen_vl_utils``).
Resolution is never changed. File extensions in the source are not trusted: the
format is read from the file contents.

Usage
-----
This script only writes the dataset to a local folder:

  uv run python scripts/data/mipr_retrieval/create_data.py --out work/mipr

The statistics and the upload are then done with MTEB, loading that folder
through the task:

  task = mteb.get_task("MIPRIT2ITRetrieval")
  task.metadata.dataset = {"path": "work/mipr", "revision": "main"}
  task.calculate_descriptive_statistics(overwrite_results=True)
  task.push_dataset_to_hub("mteb/MIPRIT2ITRetrieval")
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import Dataset, Features, Image, Value
from huggingface_hub import snapshot_download
from PIL import Image as PILImage
from PIL import ImageOps
from tqdm import tqdm

SOURCE_REPO = "leequeue/MIPR"
SOURCE_REVISION = "3a03c3101d493b6e10a3fa3b32bedadede8973ba"
SPLIT = "test"

# Gains used for nDCG in the MIPR paper; every other grade has gain 0.
GAINS = {"L1": 2, "L2": 1}
GRADES = ("L1", "L2", "N1", "N2", "N3")
# Formats every Pillow build decodes without plugins and whose bytes are kept.
KEEP_FORMATS = {"JPEG", "PNG", "WEBP"}
SHARD_BYTES = 400 * 1024 * 1024  # of source image files per parquet shard

# Lets `datasets` find the three configs when the folder is loaded locally. The
# dataset card on the Hub is written by `task.push_dataset_to_hub`.
LOCAL_CONFIGS = """---
configs:
- config_name: corpus
  data_files:
  - split: test
    path: corpus/test-*
- config_name: queries
  data_files:
  - split: test
    path: queries/test-*
- config_name: qrels
  data_files:
  - split: test
    path: qrels/test-*
---
"""


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_image(path: str) -> tuple[dict, dict]:
    """Return the stored image and a record of what was done to the file.

    The stored image is the ``{"bytes", "path"}`` dict of the ``datasets`` Image
    feature. Every file is fully decoded, so an unreadable file raises here.
    """
    raw = Path(path).read_bytes()
    with PILImage.open(io.BytesIO(raw)) as image:
        fmt, mode = image.format, image.mode
        frames = getattr(image, "n_frames", 1)
        info = {
            "file": Path(path).name,
            "format": fmt,
            "mode": mode,
            "frames": frames,
            "width": image.width,
            "height": image.height,
        }
        image.load()
        if fmt in KEEP_FORMATS and mode == "RGB" and frames == 1:
            return {"bytes": raw, "path": Path(path).name}, {**info, "converted": False}
        image.seek(0)
        # datasets applies the EXIF orientation when it decodes the kept files;
        # PNG drops EXIF, so apply it to the pixels here.
        frame = ImageOps.exif_transpose(image)
        if frame.mode == "RGBA":
            rgb = PILImage.new("RGB", frame.size, (255, 255, 255))
            rgb.paste(frame, mask=frame.getchannel("A"))
        else:
            rgb = frame.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, format="PNG", optimize=True)
    return {"bytes": buffer.getvalue(), "path": None}, {**info, "converted": True}


def write_media_config(
    out: Path,
    config: str,
    rows: list[dict],
    image_paths: list[Path],
    features: Features,
    pool: ProcessPoolExecutor,
) -> list[dict]:
    """Write one config as parquet shards with the image bytes embedded.

    Rows are processed a shard at a time, so the whole corpus is never held in
    memory. Returns one record per row describing what was done to its image.
    """
    folder = out / config
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{SPLIT}-*.parquet"):
        old.unlink()
    total_bytes = sum(p.stat().st_size for p in image_paths)
    num_shards = max(1, -(-total_bytes // SHARD_BYTES))
    bounds = [round(i * len(rows) / num_shards) for i in range(num_shards + 1)]
    records = []
    progress = tqdm(total=len(rows), desc=config)
    for index in range(num_shards):
        start, stop = bounds[index], bounds[index + 1]
        paths = [str(p) for p in image_paths[start:stop]]
        encoded = list(pool.map(encode_image, paths, chunksize=8))
        shard = Dataset.from_list(
            [
                {name: stored if name == "image" else row[name] for name in features}
                for row, (stored, _) in zip(rows[start:stop], encoded, strict=True)
            ],
            features=features,
        )
        shard.to_parquet(folder / f"{SPLIT}-{index:05d}-of-{num_shards:05d}.parquet")
        records += [info for _, info in encoded]
        progress.update(stop - start)
    progress.close()
    return records


def build(source: Path, out: Path, workers: int) -> dict:
    data = source / "data"
    src_queries = read_jsonl(data / "mipr_query.jsonl")
    src_corpus = read_jsonl(data / "mipr_corpus.jsonl")
    src_qrels = read_jsonl(data / "mipr_annotation.jsonl")

    queries = [{"id": str(q["idx"]), "text": q["query"]} for q in src_queries]
    corpus = [
        {
            "id": str(d["item_id"]),
            "text": d["title"],
            "category": d["treecate_full_path"],
        }
        for d in src_corpus
    ]
    qrels = [
        {
            "query-id": str(row["idx"]),
            "corpus-id": str(item["item_id"]),
            "score": GAINS[item["final_grade"]],
        }
        for row in src_qrels
        for item in row["items"]
        if item["final_grade"] in GAINS
    ]
    grades = Counter(item["final_grade"] for row in src_qrels for item in row["items"])
    query_paths = [data / "images/query_images" / q["image_url"] for q in src_queries]
    corpus_paths = [data / "images/product_images" / d["pict_url"] for d in src_corpus]

    qids, cids = {q["id"] for q in queries}, {d["id"] for d in corpus}
    assert len(qids) == len(queries), "duplicate query id"
    assert len(cids) == len(corpus), "duplicate corpus id"
    assert not qids & cids, "a query id collides with a corpus id"
    assert all(q["text"].strip() for q in queries), "empty query text"
    assert all(d["text"].strip() for d in corpus), "empty product title"
    assert all(d["category"] for d in corpus), "missing product category"
    assert {r["query-id"] for r in qrels} == qids, "a query has no L1 or L2 product"
    assert {r["corpus-id"] for r in qrels} <= cids, "qrels point at a missing product"
    pairs = {(r["query-id"], r["corpus-id"]) for r in qrels}
    assert len(pairs) == len(qrels), "duplicate (query, product) judgment"
    assert set(grades) <= set(GRADES), f"unexpected grades: {set(grades)}"
    missing = [p for p in query_paths + corpus_paths if not p.is_file()]
    assert not missing, f"{len(missing)} image files are missing, e.g. {missing[:3]}"

    # image before text: the order in which MTEB hands the columns to a model
    text_features = {"id": Value("string"), "image": Image(), "text": Value("string")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        query_records = write_media_config(
            out, "queries", queries, query_paths, Features(text_features), pool
        )
        corpus_records = write_media_config(
            out,
            "corpus",
            corpus,
            corpus_paths,
            Features({**text_features, "category": Value("string")}),
            pool,
        )
    (out / "qrels").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(
        qrels,
        features=Features(
            {
                "query-id": Value("string"),
                "corpus-id": Value("string"),
                "score": Value("int32"),
            }
        ),
    ).to_parquet(out / "qrels" / f"{SPLIT}-00000-of-00001.parquet")

    # queries that share a photo point at the same source file
    by_file = {
        **{f"query_images/{r['file']}": r for r in query_records},
        **{f"product_images/{r['file']}": r for r in corpus_records},
    }
    converted = {f: r for f, r in by_file.items() if r["converted"]}
    (out / "converted_images.json").write_text(
        json.dumps(converted, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "source formats:", Counter((r["format"], r["mode"]) for r in by_file.values())
    )
    stats = {
        "n_queries": len(queries),
        "n_corpus": len(corpus),
        "n_qrels": len(qrels),
        "n_query_images": len({str(p) for p in query_paths}),
        "n_images": len(by_file),
        "n_converted": len(converted),
        "n_kept": len(by_file) - len(converted),
        **{f"n_{g}": grades[g] for g in GRADES},
    }
    print(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("--out", default="work/mipr", help="local dataset folder")
    ap.add_argument("--source", help="local copy of the source repo (else downloaded)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    source = (
        Path(args.source)
        if args.source
        else Path(
            snapshot_download(
                SOURCE_REPO,
                repo_type="dataset",
                revision=SOURCE_REVISION,
                allow_patterns=["data/*.jsonl", "data/images/**"],
            )
        )
    )
    out = Path(args.out)
    build(source, out, args.workers)
    (out / "README.md").write_text(LOCAL_CONFIGS, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
