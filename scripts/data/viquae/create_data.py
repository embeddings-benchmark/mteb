"""Build ViQuAEIT2ITRetrieval from ViQuAE (Lerner et al., SIGIR 2022).

See README.md in this folder for the design and the statistics of the build.

Stages (each one caches its output in --work, so a rerun resumes):

  select   read the questions, the knowledge base (KB), the passages, the
           official qrels and the official DPR+CLIP run, and choose the
           queries, the corpus passages and the qrels. Writes selection.json.
  images   stream the KB image archive (about 113 GB, never stored) and the
           question image archive, and keep only the files that are needed.
  write    keep the corpus of the final queries (see `corpus_rule`), re-encode
           the images that need it and write the queries, corpus and qrels
           configs as parquet.
  verify   open every stored image with Pillow's default limits and count
           the failures (must be 0).

The full build needs about 30 GB of disk and 24 GB of RAM, and was run on a
Modal CPU container:

  uv run python scripts/data/viquae/create_data.py --work=/data/work --out=/data/ViQuAEIT2ITRetrieval --stages=select,images,write,verify

Upload (not done by this script):

  task = mteb.get_task("ViQuAEIT2ITRetrieval")
  task.metadata.dataset = {"path": "/data/ViQuAEIT2ITRetrieval", "revision": "main"}
  task.calculate_descriptive_statistics(overwrite_results=True)
  task.push_dataset_to_hub("omkar334/ViQuAEIT2ITRetrieval_133k")
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import shutil
import subprocess
import tarfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = "PaulLerner"
# Pinned revisions of the source repositories on the Hugging Face Hub.
REVISIONS = {
    "viquae_dataset": "779bec48cd16da60a0f217c39cb6b57f16cbc06b",
    "viquae_wikipedia": "003b63177d1d4a2865d1e437b7a84817e42bb32d",
    "viquae_v4-alpha_passages": "2bdb54008f1d1095084b28f07f284f55c1b48ef2",
    "viquae_images": "0f9179e71a05d365e485aeefe07f19d041d7e76c",
    "viquae_all_images": "800a1b34736e3f105621b578e15cc7de2a834eb8",
}
# Official qrels and DPR+CLIP run of the authors (GitHub, PaulLerner/ViQuAE).
GITHUB_COMMIT = "15c15acb91e1d476e4b869e5c13e8d1471f586b8"
GITHUB = f"https://raw.githubusercontent.com/PaulLerner/ViQuAE/{GITHUB_COMMIT}"
QRELS_URL = f"{GITHUB}/experiments/ir/all_qrels.json"
RUN_URL = f"{GITHUB}/experiments/ir/viquae/dpr+clip-cross-modal/test_run.json"
KB_FILES = [
    "humans_with_faces.jsonl.gz",
    "humans_without_faces.jsonl.gz",
    "non_humans.jsonl.gz",
]
SEP = " [SEP] "
SPLIT = "test"
SEED = 0
# Images whose longest side is larger are downscaled (a few Commons files have
# more than 100M pixels, above Pillow's decompression bomb limit).
MAX_SIDE = 2048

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


def log(*args) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def hf_file(repo: str, filename: str, cache: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            f"{REPO}/{repo}",
            filename,
            repo_type="dataset",
            revision=REVISIONS[repo],
            cache_dir=str(cache),
        )
    )


def hf_url(repo: str, filename: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/{repo}/resolve/{REVISIONS[repo]}/{filename}"


def fetch_json(url: str, dest: Path) -> dict:
    import urllib.request

    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return json.loads(dest.read_text())


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^0-9a-z]+", " ", text)
    return " ".join(text.split())


# --------------------------------------------------------------------------- select


def read_kb(cache: Path) -> dict[str, dict]:
    """Title -> {wikidata_id, image, url} for every KB article."""
    import orjson

    kb = {}
    for name in KB_FILES:
        path = hf_file("viquae_wikipedia", name, cache)
        n = 0
        with gzip.open(path, "rb") as f:
            for line in f:
                row = orjson.loads(line)
                kb[row["wikipedia_title"]] = {
                    "wikidata_id": row["wikidata_info"]["wikidata_id"],
                    "image": row.get("image") or "",
                    "file": name,
                }
                n += 1
        log(f"KB {name}: {n} articles")
    return kb


def read_passage_titles(cache: Path) -> tuple[list[str], dict[str, list[int]]]:
    """Return the passage files and, for every title, the passage row ids."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    repo = "viquae_v4-alpha_passages"
    files = sorted(
        s.rfilename
        for s in HfApi()
        .dataset_info(f"{REPO}/{repo}", revision=REVISIONS[repo])
        .siblings
        if s.rfilename.endswith(".parquet")
    )
    by_title: dict[str, list[int]] = defaultdict(list)
    offset = 0
    for name in files:
        table = pq.read_table(hf_file(repo, name, cache), columns=["passage"])
        titles = pc.list_element(
            pc.split_pattern(table["passage"], pattern=SEP, max_splits=1), 0
        ).to_pylist()
        for i, title in enumerate(titles):
            by_title[title].append(offset + i)
        offset += len(titles)
        log(f"passages {name}: {len(titles)} (total {offset})")
    return files, by_title


def load_passages(cache: Path, files: list[str], ids: set[int]) -> dict[int, str]:
    import pyarrow.parquet as pq

    out, offset = {}, 0
    for name in files:
        col = pq.read_table(
            hf_file("viquae_v4-alpha_passages", name, cache), columns=["passage"]
        )["passage"]
        local = sorted(i - offset for i in ids if offset <= i < offset + len(col))
        for i, text in zip(local, col.take(local).to_pylist()):
            out[offset + i] = text
        offset += len(col)
    return out


def official_passages(qrels_all: dict) -> set[int]:
    """Passages that the official qrels mark relevant for any question."""
    return {int(p) for v in qrels_all.values() for p, s in v.items() if s > 0}


def select(args, work: Path) -> dict:
    cache = work / "hf"
    questions = [
        json.loads(line)
        for line in hf_file("viquae_dataset", f"{SPLIT}.jsonl", cache)
        .read_text()
        .splitlines()
        if line.strip()
    ]
    qrels_all = fetch_json(QRELS_URL, work / "all_qrels.json")
    run = fetch_json(RUN_URL, work / "dpr_clip_test_run.json")
    kb = read_kb(cache)
    files, by_title = read_passage_titles(cache)
    title_of = {pid: t for t, pids in by_title.items() for pid in pids}
    by_qid: dict[str, list[str]] = defaultdict(list)
    for title, art in kb.items():
        by_qid[art["wikidata_id"]].append(title)

    drops: Counter = Counter()
    queries, qrels, gold_titles = [], {}, set()
    for q in questions:
        titles = [t for t in by_qid.get(q["wikidata_id"], []) if t in by_title]
        if len(titles) != 1:
            drops["entity not found once in KB with passages"] += 1
            continue
        title = titles[0]
        if not kb[title]["image"]:
            drops["entity article has no image"] += 1
            continue
        gold = set(by_title[title])
        official = {int(p) for p, s in qrels_all.get(q["id"], {}).items() if s > 0}
        relevant = sorted(gold & official)
        if not relevant:
            drops["no official relevant passage in the entity article"] += 1
            continue
        queries.append(q)
        qrels[q["id"]] = relevant
        gold_titles.add(title)
    log("queries kept", len(queries), "dropped", dict(drops))

    # Pool: every passage of every gold article, plus every passage that the
    # authors' DPR+CLIP test run retrieves for a query (its full depth, 100 per
    # question), except passages from other articles that are in the official
    # qrels of any question: they contain an answer string, so they could
    # answer the question too and would be false negatives. `write` keeps the
    # part of the pool that belongs to the final queries (`corpus_rule`).
    official_any = official_passages(qrels_all)
    gold_ids = {pid for t in gold_titles for pid in by_title[t]}
    negatives = set()
    neg_per_query = []
    for q in queries:
        n = 0
        for pid in run[q["id"]]:
            pid = int(pid)
            if pid in gold_ids:
                continue
            if pid in official_any or not kb.get(title_of[pid], {}).get("image"):
                continue
            negatives.add(pid)
            n += 1
        neg_per_query.append(n)

    corpus_ids = sorted(gold_ids | negatives)
    texts = load_passages(cache, files, set(corpus_ids))
    corpus = []
    for pid in corpus_ids:
        title, _, body = texts[pid].partition(SEP)
        corpus.append(
            {
                "id": str(pid),
                "title": title,
                "body": body.strip(),
                "image": kb[title]["image"],
            }
        )

    # Answer containment of the relevant passages (sanity check of the ids).
    contains = []
    for q in queries:
        answers = {normalize(a) for a in q["output"]["answer"]} - {""}
        for pid in qrels[q["id"]]:
            text = normalize(texts[pid])
            contains.append(any(f" {a} " in f" {text} " for a in answers))

    stats = {
        "n_questions": len(questions),
        "n_queries": len(queries),
        "drops": dict(drops),
        "n_entities": len(gold_titles),
        "n_gold_article_passages": len(gold_ids),
        "n_negative_passages": len(negatives),
        "run_depth": sorted({len(run[q["id"]]) for q in queries}),
        "mean_negatives_found_per_query": sum(neg_per_query) / len(neg_per_query),
        "n_corpus": len(corpus),
        "n_corpus_articles": len({d["title"] for d in corpus}),
        "n_corpus_images": len({d["image"] for d in corpus}),
        "n_qrels": sum(len(v) for v in qrels.values()),
        "relevant_contains_answer_rate": sum(contains) / len(contains),
        "n_kb_articles": len(kb),
        "n_passages_total": len(title_of),
    }
    log(json.dumps(stats, indent=2))
    selection = {
        "stats": stats,
        "queries": [
            {
                "id": q["id"],
                "text": q["input"],
                "image": q["image"],
                "wikidata_id": q["wikidata_id"],
                "original_question": q["original_question"],
                "answer": q["output"]["original_answer"],
            }
            for q in queries
        ],
        "corpus": corpus,
        "qrels": qrels,
    }
    return selection


# --------------------------------------------------------------------------- images


def stream_tar(urls: list[str], wanted: set[str], dest: Path) -> set[str]:
    """Stream a (split) .tar.gz from URLs and keep the members in `wanted`.

    Members are matched by base name. Returns the names that were found.
    """
    dest.mkdir(parents=True, exist_ok=True)
    found = {p.name for p in dest.iterdir()} & wanted
    todo = wanted - found
    if not todo:
        return found
    curl = subprocess.Popen(
        ["curl", "-sfL", "--retry", "5", *urls], stdout=subprocess.PIPE
    )
    pigz = subprocess.Popen(
        ["pigz", "-dc"], stdin=curl.stdout, stdout=subprocess.PIPE, bufsize=1 << 20
    )
    n = 0
    with tarfile.open(fileobj=pigz.stdout, mode="r|") as tar:
        for member in tar:
            n += 1
            if n % 200000 == 0:
                log(f"  scanned {n} members, kept {len(found)}")
            name = Path(member.name).name
            if member.isfile() and name in todo:
                (dest / name).write_bytes(tar.extractfile(member).read())
                found.add(name)
    pigz.wait()
    curl.wait()
    log(f"  scanned {n} members, kept {len(found)} of {len(wanted)}")
    return found


def images(selection: dict, work: Path) -> dict:
    q_names = {q["image"] for q in selection["queries"]}
    c_names = {d["image"] for d in selection["corpus"]}
    q_found = stream_tar(
        [hf_url("viquae_images", "images.tar.gz")], q_names, work / "query_images"
    )
    from huggingface_hub import HfApi

    parts = sorted(
        s.rfilename
        for s in HfApi()
        .dataset_info(
            f"{REPO}/viquae_all_images", revision=REVISIONS["viquae_all_images"]
        )
        .siblings
        if s.rfilename.startswith("parts/")
    )
    c_found = stream_tar(
        [hf_url("viquae_all_images", p) for p in parts], c_names, work / "kb_images"
    )
    return {
        "query_images_missing": sorted(q_names - q_found),
        "kb_images_missing": sorted(c_names - c_found),
    }


# --------------------------------------------------------------------------- write


# Modes with more than 8 bits per sample. `convert("RGB")` clips their values
# at 255 instead of scaling them, so a 16-bit photo turns (almost) white.
HIGH_BIT_MODES = {"I", "F", "I;16", "I;16B", "I;16L", "I;16N"}


def to_8bit(im):
    """Scale a single channel image with more than 8 bits to mode L.

    Integer images are divided by 257 (65535 -> 255) when they use more than
    8 bits, float images are scaled from [0, 1] when they fit in it. Anything
    else (for instance signed 32-bit data) is stretched from its own min to
    max. 8-bit data stored in a wide mode is kept as is.
    """
    import numpy as np
    from PIL import Image as PILImage

    a = np.asarray(im, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    if im.mode == "F" and lo >= 0 and hi <= 1:
        a = a * 255
    elif im.mode != "F" and lo >= 0 and hi <= 255:
        pass
    elif im.mode != "F" and lo >= 0 and hi <= 65535:
        a = a / 257
    elif hi > lo:
        a = (a - lo) / (hi - lo) * 255
    else:
        a = np.zeros_like(a)
    return PILImage.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def encode_image(path: Path) -> tuple[dict | None, str]:
    """Bytes for the `datasets` Image feature, converting what is not plain RGB."""
    from PIL import Image as PILImage
    from PIL import ImageOps, PngImagePlugin

    # Some Commons PNGs carry text chunks or ICC profiles of several MB, which
    # Pillow refuses to open by default. Read them here, never keep such bytes.
    PngImagePlugin.MAX_TEXT_CHUNK = PngImagePlugin.MAX_TEXT_MEMORY = 1 << 30
    PILImage.MAX_IMAGE_PIXELS = None  # large images are downscaled below
    raw = path.read_bytes()
    try:
        with PILImage.open(io.BytesIO(raw)) as im:
            fmt, mode, frames = im.format, im.mode, getattr(im, "n_frames", 1)
            im.load()
            # Pillow applies the same size limit to compressed text chunks and to
            # the ICC profile (iCCP), so PNGs with either are re-encoded.
            has_text = fmt == "PNG" and (
                bool(getattr(im, "text", None)) or "icc_profile" in im.info
            )
            big = max(im.size) > MAX_SIDE
            if (
                fmt in {"JPEG", "PNG", "WEBP"}
                and mode == "RGB"
                and frames == 1
                and not has_text
                and not big
            ):
                return {"bytes": raw, "path": None}, "kept"
            im.seek(0)
            frame = ImageOps.exif_transpose(im)
            scaled = frame.mode in HIGH_BIT_MODES
            if scaled:
                frame = to_8bit(frame)
            if frame.mode in {"RGBA", "LA", "P", "PA"}:
                frame = frame.convert("RGBA")
                rgb = PILImage.new("RGB", frame.size, (255, 255, 255))
                rgb.paste(frame, mask=frame.getchannel("A"))
            else:
                rgb = frame.convert("RGB")
            if big:
                rgb.thumbnail((MAX_SIDE, MAX_SIDE), PILImage.Resampling.LANCZOS)
    except Exception as e:  # noqa: BLE001
        return None, f"undecodable: {type(e).__name__}"
    buf = io.BytesIO()
    # Pillow writes `info["icc_profile"]` back by default, so drop all metadata:
    # no text chunks, ICC profile or EXIF in the stored files.
    rgb.info = {}
    if fmt == "JPEG":
        rgb.save(buf, format="JPEG", quality=90)
    else:
        rgb.save(buf, format="PNG", optimize=True)
    status = "resized" if big else "scaled 16-bit" if scaled else "converted"
    return {"bytes": buf.getvalue(), "path": None}, status


def ahash(data: bytes) -> int:
    from PIL import Image as PILImage

    im = PILImage.open(io.BytesIO(data)).convert("L").resize((16, 16))
    px = list(im.getdata())
    mean = sum(px) / len(px)
    return sum(1 << i for i, p in enumerate(px) if p > mean)


def corpus_rule(
    corpus: list[dict], queries: list[tuple[dict, list[str]]], work: Path
) -> tuple[list[dict], dict]:
    """The corpus of the final queries, without sampling or caps.

    It holds every passage of the gold article of every final query, and every
    passage of the authors' DPR+CLIP test run for a final query (all 100 per
    question) that is not from one of those articles and is not in the
    official qrels of any question (see `select`). The pool of `select` is
    built the same way from the queries before the image checks of `write`,
    so this only removes the passages that belong to dropped queries alone.
    """
    by_id = {d["id"]: d for d in corpus}
    gold_titles = {by_id[rel[0]]["title"] for _, rel in queries}
    gold = {d["id"] for d in corpus if d["title"] in gold_titles}
    run = json.loads((work / "dpr_clip_test_run.json").read_text())
    official_any = {
        str(p)
        for p in official_passages(json.loads((work / "all_qrels.json").read_text()))
    }
    hard = set()
    for q, _ in queries:
        for pid in run[q["id"]]:
            if pid in by_id and pid not in gold and pid not in official_any:
                hard.add(pid)
    keep = gold | hard
    kept = [d for d in corpus if d["id"] in keep]
    stats = {
        "pool_corpus": len(corpus),
        "n_relevant_passages": len({p for _, rel in queries for p in rel}),
        "n_gold_article_passages": len(gold),
        "n_gold_articles": len(gold_titles),
        "n_run_passages": len(hard),
        "n_corpus": len(kept),
        "n_corpus_articles": len({d["title"] for d in kept}),
    }
    return kept, stats


def write(selection: dict, work: Path, out: Path, args) -> dict:
    from datasets import Dataset, Features, Image, Value

    status: Counter = Counter()
    q_img, c_img = {}, {}
    for name in {q["image"] for q in selection["queries"]}:
        q_img[name], s = encode_image(work / "query_images" / name)
        status[f"query {s.split(':')[0]}"] += 1
    for name in {d["image"] for d in selection["corpus"]}:
        path = work / "kb_images" / name
        if not path.exists():
            c_img[name], s = None, "missing"
        else:
            c_img[name], s = encode_image(path)
        status[f"corpus {s.split(':')[0]}"] += 1

    # Queries whose photo is the article's own image (exact or near copy) are
    # dropped: retrieval would reduce to image matching.
    drops: Counter = Counter()
    corpus = [d for d in selection["corpus"] if c_img.get(d["image"])]
    drops["corpus passage without a usable image"] = len(selection["corpus"]) - len(
        corpus
    )
    corpus_ids = {d["id"] for d in corpus}
    by_id = {d["id"]: d for d in corpus}
    hashes = {}
    queries = []
    for q in selection["queries"]:
        if not q_img.get(q["image"]):
            drops["query image missing or undecodable"] += 1
            continue
        rel = [str(p) for p in selection["qrels"][q["id"]] if str(p) in corpus_ids]
        if not rel:
            drops["no relevant passage left in corpus"] += 1
            continue
        gold_image = by_id[rel[0]]["image"]
        if Path(gold_image).name == Path(q["image"]).name:
            drops["query image is the article image file"] += 1
            continue
        qb, cb = q_img[q["image"]]["bytes"], c_img[gold_image]["bytes"]
        if hashlib.sha1(qb).digest() == hashlib.sha1(cb).digest():
            drops["query image identical to article image"] += 1
            continue
        for key, data in (("q", qb), ("c", cb)):
            if (key, id(data)) not in hashes:
                hashes[(key, id(data))] = ahash(data)
        dist = bin(hashes[("q", id(qb))] ^ hashes[("c", id(cb))]).count("1")
        if dist <= args.near_dup:
            drops["query image near duplicate of article image"] += 1
            continue
        queries.append((q, rel))
    corpus, rule_stats = corpus_rule(corpus, queries, work)
    log(json.dumps(rule_stats, indent=2))

    for config in ("queries", "corpus", "qrels"):  # no stale shards of a rerun
        shutil.rmtree(out / config, ignore_errors=True)
    qfeat = Features({"id": Value("string"), "image": Image(), "text": Value("string")})
    cfeat = Features({"id": Value("string"), "image": Image(), "text": Value("string")})
    (out / "queries").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(
        [
            {"id": q["id"], "image": q_img[q["image"]], "text": q["text"]}
            for q, _ in queries
        ],
        features=qfeat,
    ).to_parquet(out / "queries" / f"{SPLIT}-00000-of-00001.parquet")

    (out / "corpus").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    order = sorted(corpus, key=lambda d: int(d["id"]))
    rng.shuffle(order)  # no article clustering by position in the corpus
    shard = 5000
    n_shards = -(-len(order) // shard)
    for i in range(n_shards):
        rows = [
            {
                "id": d["id"],
                "image": c_img[d["image"]],
                "text": f"{d['title']}\n{d['body']}",
            }
            for d in order[i * shard : (i + 1) * shard]
        ]
        Dataset.from_list(rows, features=cfeat).to_parquet(
            out / "corpus" / f"{SPLIT}-{i:05d}-of-{n_shards:05d}.parquet"
        )
    (out / "qrels").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(
        [
            {"query-id": q["id"], "corpus-id": pid, "score": 1}
            for q, rel in queries
            for pid in rel
        ],
        features=Features(
            {
                "query-id": Value("string"),
                "corpus-id": Value("string"),
                "score": Value("int32"),
            }
        ),
    ).to_parquet(out / "qrels" / f"{SPLIT}-00000-of-00001.parquet")
    (out / "README.md").write_text(LOCAL_CONFIGS)
    stats = {
        "corpus_rule": rule_stats,
        "image_status": dict(status),
        "write_drops": dict(drops),
        "n_queries": len(queries),
        "n_corpus": len(corpus),
        "n_corpus_images": len({d["image"] for d in corpus}),
        "n_qrels": sum(len(r) for _, r in queries),
    }
    log(json.dumps(stats, indent=2))
    return stats


def verify(out: Path) -> dict:
    """Decode every stored image with Pillow's default limits."""
    import warnings

    import pyarrow.parquet as pq
    from PIL import Image as PILImage
    from PIL import ImageFile, PngImagePlugin

    # Stages run in their own process, but make sure the defaults apply.
    PngImagePlugin.MAX_TEXT_CHUNK = ImageFile.SAFEBLOCK
    PngImagePlugin.MAX_TEXT_MEMORY = 64 * ImageFile.SAFEBLOCK
    PILImage.MAX_IMAGE_PIXELS = int(1024 * 1024 * 1024 // 4 // 3)
    warnings.simplefilter("error", PILImage.DecompressionBombWarning)
    result: dict = {}
    for config in ("queries", "corpus"):
        counts: Counter = Counter()
        errors: Counter = Counter()
        for path in sorted((out / config).glob("*.parquet")):
            col = pq.read_table(path, columns=["image"])["image"]
            for cell in col.to_pylist():
                try:
                    with PILImage.open(io.BytesIO(cell["bytes"])) as im:
                        im.load()
                        counts[f"{im.format} {im.mode}"] += 1
                        # Some Pillow versions accept large iCCP or text chunks
                        # that others refuse, so any such PNG is a failure.
                        if im.format == "PNG" and (
                            "icc_profile" in im.info or getattr(im, "text", None)
                        ):
                            raise ValueError("PNG with ICC profile or text chunks")
                except Exception as e:  # noqa: BLE001
                    errors[f"{type(e).__name__}: {str(e)[:80]}"] += 1
        result[config] = {
            "n_images": sum(counts.values()) + sum(errors.values()),
            "n_failures": sum(errors.values()),
            "formats": dict(counts),
            "errors": dict(errors),
        }
        log(config, json.dumps(result[config]))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("--work", default="work/viquae")
    ap.add_argument("--out", default="work/viquae/ViQuAEIT2ITRetrieval")
    ap.add_argument("--near-dup", type=int, default=10, help="max aHash distance")
    ap.add_argument("--stages", default="select,images,write")
    args = ap.parse_args()
    work, out = Path(args.work), Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    stages = args.stages.split(",")
    sel_path = work / "selection.json"
    if "select" in stages or not sel_path.exists():
        selection = select(args, work)
        sel_path.write_text(json.dumps(selection))
    selection = json.loads(sel_path.read_text())
    report = {"select": selection["stats"]}
    if "images" in stages:
        report["images"] = images(selection, work)
        log(
            "missing images: query",
            len(report["images"]["query_images_missing"]),
            "kb",
            len(report["images"]["kb_images_missing"]),
        )
    if "write" in stages:
        report["write"] = write(selection, work, out, args)
    if "verify" in stages:
        report["verify"] = verify(out)
    old = work / "build_report.json"
    if old.exists():  # keep the results of stages that did not run now
        report = {**json.loads(old.read_text()), **report}
    old.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
