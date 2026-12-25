"""Build the OmniWikiVT2IRetrieval video+text-to-page-screenshot retrieval dataset (vt2i).

Each query pairs a Wikimedia Commons video with an encyclopedic question from WikiVideoQA
(aimagelab/WikiVideoQA, arXiv:2612.04507); the gold document is the English Wikipedia page
screenshot (from Tevatron/wiki-ss-corpus, DSE EMNLP 2024) of the target entity depicted in the
video.

Sources (row-aligned; doc_id == 0-based row index in Tevatron/wiki-ss-corpus):
  aimagelab/WikiVideoQA    validation + test splits (21,762 QA pairs) + 200k KB
  Tevatron/wiki-ss-corpus  docid (Wikipedia pageid), title, text (top-500 words), image (809 shards)

Curation filters (all recorded in output/stats.json):
  1. Target entity (qid -> enwiki pageid/title) exists in Tevatron/wiki-ss-corpus.
  2. Query video is .webm, 10-180s, <=100 MiB raw, >=64x64 resolution, VP8/VP9 (AV1 re-encoded to VP9), and decodable by torchcodec.
  3. Query video (exact filename or stem) is NOT embedded on the target Wikipedia page (no frame overlap).
  4. Supporting `evidence` appears inside the wiki-ss-corpus top-500-word screenshot `text`.
  5. Purely visual appearance questions (what color/shape/look like) are excluded.
  6. One representative question per unique (video, target_doc) pair is kept (exact evidence
     match preferred; duplicate questions avoided within multi-entity videos).
  7. Selected queries in EXCLUDED_SAMPLE_IDS are dropped: they can be answered without the video,
     several pages fit them, or the video or screenshot does not support them. Their pages stay in the corpus.

Corpus:
  (WikiVideoQA 200k KB INTERSECT Tevatron/wiki-ss-corpus) UNION gold target docs.
  Stays independent of Tevatron/wiki-ss-nq train while preserving WikiVideoQA's InfoSeek +
  CLIP visual-neighbor distractors. Reference counts (2026-12, validation+test): 353 queries /
  332 unique videos / 353 qrels / 328 gold docs / 50,820 corpus pages.

Usage:
  python create_data.py                      # writes mapping files under output/
  python create_data.py --materialize        # downloads & torchcodec-verifies videos + extracts corpus shards
  python create_data.py --push-to-hub mteb/OmniWikiVT2IRetrieval
                                             # computes MTEB descriptive stats, then calls task.push_dataset_to_hub()
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import resource
import struct
import subprocess
import time
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote

import requests
from datasets import Dataset, Features, Image, Value, Video, load_dataset

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
WVQA_REPO = "aimagelab/WikiVideoQA"
WVQA_KB_ZIP_URL = (
    "https://huggingface.co/datasets/aimagelab/WikiVideoQA/resolve/main/"
    "kb_videoqa_retrieval_v1_20261127_r5.zip"
)
WVQA_KB_200K_ENTRY = (
    "kb_videoqa_retrieval_v1_20261127_r5/knowledge_bases/200k/"
    "wiki200k_canonical_qid.json"
)
CORPUS_REPO = "Tevatron/wiki-ss-corpus"
CORPUS_NUM_SHARDS = 809
SHARDS_PER_CORPUS_GROUP = 24  # 809 / 24 -> 34 output parquet shards (~500 MB each)

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKI_API = "https://en.wikipedia.org/w/api.php"
UA = "OmniWikiVT2IRetrievalBuilder/1.0 (https://github.com/embeddings-benchmark/mteb; mteb dataset build)"

VIDEO_EXT = (".webm",)
EMBED_VIDEO_EXT = (".webm", ".ogv", ".ogg", ".mpg", ".mpeg", ".mp4")
VIDEO_MIN_SEC = 10.0
VIDEO_MAX_SEC = 180.0
VIDEO_MAX_BYTES = 100 * 1024 * 1024  # 100 MiB lossless cap
API_BATCH = 50

VISUAL_ONLY_RE = re.compile(
    r"\b(what color|what colour|what shape|what does .* look like)\b", re.I
)
EVIDENCE_MIN_TOKEN_COV = 0.80

# The first two groups were found by reading all 376 selected questions next to the title of their gold
# page, the others by comparing video frames with the page for a random 72 of the remaining 362.
EXCLUDED_SAMPLE_IDS = {
    # the question does not refer to the video and stands on its own
    "Q105674:003:qa04",  # Running
    "Q107617:002:qa01",  # Rotation
    "Q11642:000:qa04",  # Pottery
    "Q14685965:000:qa02",  # Innoventions (Epcot)
    "Q179969:000:qa01",  # Air Force One
    "Q221488:003:qa01",  # Pedestrian
    "Q242256:003:qa02",  # Closed-circuit television
    "Q2537:000:qa04",  # Natural satellite
    "Q4576564:000:qa01",  # Adapter
    "Q60407805:000:qa04",  # Yutu-2
    "Q7168554:000:qa01",  # Perimeter fence
    "Q7569:004:qa02",  # Child
    # the question fits every solar eclipse page in the corpus
    "Q1165834:000:qa01",  # Solar eclipse of May 20, 2012
    "Q3075590:000:qa01",  # Solar eclipse of October 14, 2023
    # the answer is below the part of the page shown in the screenshot
    "Q25327:003:qa01",  # Coccinellidae
    "Q622493:001:qa04",  # Walkman
    "Q964781:000:qa02",  # Gatteville Lighthouse
    # the video does not show which entity is meant
    "Q1262971:000:qa02",  # Personal flotation device
    "Q173708:000:qa01",  # Perseids
    "Q367943:003:qa02",  # Perito Moreno Glacier
    "Q49073292:000:qa02",  # Sherpa Peak
    "Q5305455:000:qa01",  # Dragontail Peak
    # the video shows a different insect
    "Q575956:000:qa01",  # Xeris spectrum
}

EXPECTED = {
    "queries": 353,
    "unique_videos": 332,
    "qrels_rows": 353,
    "gold_docs": 328,
    "corpus": 50820,
}

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("OMNI_WIKI_VT2I_CACHE", os.path.join(_HERE, "cache"))
OUT_DIR = os.environ.get("OMNI_WIKI_VT2I_OUT", os.path.join(_HERE, "output"))
os.makedirs(CACHE, exist_ok=True)

UNDECODABLE_CACHE = os.path.join(CACHE, "undecodable_videos.json")
VERIFIED_CACHE = os.path.join(CACHE, "verified_videos.json")


def _read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _norm_text(s: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _video_filename(video_url: str) -> str:
    return unquote(video_url.split("/")[-1]).replace(" ", "_").lower()


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name)[:140]


# --------------------------------------------------------------------------------------
# HTTP Range helpers (Arrow IPC & remote ZIP without downloading full archives)
# --------------------------------------------------------------------------------------
class _HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.sess = requests.Session()
        self.sess.headers.update({"User-Agent": UA})
        r0 = self.sess.head(url, allow_redirects=True, timeout=30)
        r0.raise_for_status()
        self.url = r0.url
        self.size = int(r0.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b) - 1, self.size - 1)
        for attempt in range(5):
            try:
                r = self.sess.get(
                    self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60
                )
                r.raise_for_status()
                data = r.content
                b[: len(data)] = data
                self.pos += len(data)
                return len(data)
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return 0


def _parse_arrow_rb_fb(buf: bytes):
    """Parse an Arrow IPC Message FlatBuffer to get (header_type, body_len, nrows, buffers)."""
    root = struct.unpack_from("<I", buf, 0)[0]
    vt = root - struct.unpack_from("<i", buf, root)[0]

    def field_off(table: int, vtable: int, idx: int) -> int:
        pos = vtable + 4 + 2 * idx
        if pos + 2 > vtable + struct.unpack_from("<H", buf, vtable)[0]:
            return 0
        off = struct.unpack_from("<H", buf, pos)[0]
        return table + off if off else 0

    ht_p = field_off(root, vt, 1)
    ht = buf[ht_p] if ht_p else 0
    bl_p = field_off(root, vt, 3)
    bl = struct.unpack_from("<q", buf, bl_p)[0] if bl_p else 0
    hp = field_off(root, vt, 2)
    if ht != 3 or not hp:
        return ht, bl, 0, []
    rb = hp + struct.unpack_from("<I", buf, hp)[0]
    rvt = rb - struct.unpack_from("<i", buf, rb)[0]
    lp = field_off(rb, rvt, 0)
    nrows = struct.unpack_from("<q", buf, lp)[0] if lp else 0
    bp = field_off(rb, rvt, 2)
    bufs = []
    if bp:
        vec = bp + struct.unpack_from("<I", buf, bp)[0]
        n = struct.unpack_from("<I", buf, vec)[0]
        for i in range(n):
            bufs.append(struct.unpack_from("<qq", buf, vec + 4 + 16 * i))
    return ht, bl, nrows, bufs


# --------------------------------------------------------------------------------------
# Step 1. Tevatron/wiki-ss-corpus metadata: (docid == Wikipedia pageid, title) per row
# --------------------------------------------------------------------------------------
def load_wiki_ss_meta() -> dict[str, list[str]]:
    """Return {'docids': [...], 'titles': [...]} aligned to row index 0..1,267,873."""
    path = os.path.join(CACHE, "wiki_ss_corpus_meta.json")
    cached = _read_json(path)
    if cached is not None:
        return cached

    def _extract_shard(idx: int):
        url = (
            f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/main/"
            f"train/data-{idx:05d}-of-{CORPUS_NUM_SHARDS:05d}.arrow"
        )
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA})
        for attempt in range(5):
            try:
                r0 = sess.head(url, allow_redirects=True, timeout=30)
                r0.raise_for_status()
                cdn, size = r0.url, int(r0.headers["Content-Length"])

                def fetch(s: int, l: int) -> bytes:
                    if l <= 0:
                        return b""
                    r = sess.get(
                        cdn, headers={"Range": f"bytes={s}-{s + l - 1}"}, timeout=30
                    )
                    r.raise_for_status()
                    return r.content

                pos, rows = 0, []
                while pos < size:
                    hdr = fetch(pos, 1536)
                    cont, mlen = struct.unpack_from("<ii", hdr, 0)
                    if cont == 0 or mlen == 0:
                        break
                    if len(hdr) < 8 + mlen:
                        hdr = fetch(pos, 8 + mlen)
                    ht, bl, nrows, bufs = _parse_arrow_rb_fb(hdr[8 : 8 + mlen])
                    bs = pos + 8 + mlen
                    if bs % 8:
                        bs += 8 - (bs % 8)
                    if ht == 3:

                        def read_col(b_off, b_dat):
                            s = b_off[0]
                            e = b_dat[0] + b_dat[1]
                            chunk = fetch(bs + s, e - s)
                            offs = struct.unpack(f"<{nrows + 1}i", chunk[: b_off[1]])
                            dat = chunk[b_dat[0] - s :]
                            return [
                                dat[offs[i] : offs[i + 1]].decode("utf-8", "replace")
                                for i in range(nrows)
                            ]

                        ds = read_col(bufs[8], bufs[9])
                        ts = read_col(bufs[14], bufs[15])
                        rows.extend(zip(ds, ts))
                    pos = bs + bl
                    if pos % 8:
                        pos += 8 - (pos % 8)
                return idx, rows
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    shards = [None] * CORPUS_NUM_SHARDS
    with ThreadPoolExecutor(max_workers=24) as ex:
        for idx, rows in ex.map(_extract_shard, range(CORPUS_NUM_SHARDS)):
            shards[idx] = rows

    docids, titles = [], []
    for rows in shards:
        for d, t in rows:
            docids.append(d)
            titles.append(t)
    out = {"docids": docids, "titles": titles}
    _write_json(path, out)
    return out


# --------------------------------------------------------------------------------------
# Step 2. Load WikiVideoQA rows and resolve Wikidata QID -> enwiki title & pageid
# --------------------------------------------------------------------------------------
def load_wvqa_rows() -> list[dict]:
    """Load held-out validation + test splits of aimagelab/WikiVideoQA (excluding train)."""
    import pyarrow.parquet as pq

    cols = [
        "sample_id",
        "pair_id",
        "split_video_id",
        "split",
        "question",
        "answer",
        "evidence",
        "qid",
        "entity_status",
        "video_complexity_label",
        "video_url",
        "video_metadata",
    ]
    rows: list[dict] = []
    for sp in ("validation", "test"):
        local_pq = os.path.join(CACHE, f"wvqa_{sp}.parquet")
        if os.path.exists(local_pq):
            rows.extend(pq.read_table(local_pq, columns=cols).to_pylist())
        else:
            ds = load_dataset(WVQA_REPO, split=sp)
            for r in ds:
                rows.append({k: r[k] for k in cols})
    return rows


def resolve_wvqa_entities(qids: list[str]) -> dict[str, dict]:
    """Map Wikidata QID -> {'title', 'resolved_title', 'pageid'} via Wikidata + Wikipedia API."""
    path = os.path.join(CACHE, "wikivideoqa_entities.json")
    cached = _read_json(path)
    if cached is not None and all(q in cached for q in qids):
        return cached

    uniq = sorted(set(qids))

    def fetch_wd(batch):
        for attempt in range(5):
            try:
                r = requests.get(
                    WIKIDATA_API,
                    params={
                        "action": "wbgetentities",
                        "ids": "|".join(batch),
                        "props": "sitelinks",
                        "sitefilter": "enwiki",
                        "format": "json",
                    },
                    headers={"User-Agent": UA},
                    timeout=30,
                )
                if r.status_code == 429:
                    time.sleep(2 * (attempt + 1))
                    continue
                out = {}
                for qid, ent in r.json().get("entities", {}).items():
                    sl = ent.get("sitelinks", {}).get("enwiki", {})
                    if "title" in sl:
                        out[qid] = sl["title"]
                return out
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return {}

    q2t = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(fetch_wd, uniq[i : i + API_BATCH])
            for i in range(0, len(uniq), API_BATCH)
        ]
        for f in as_completed(futs):
            q2t.update(f.result())

    uniq_titles = sorted(set(q2t.values()))

    def fetch_wp(batch):
        for attempt in range(5):
            try:
                r = requests.post(
                    WIKI_API,
                    data={
                        "action": "query",
                        "titles": "|".join(batch),
                        "redirects": "1",
                        "format": "json",
                    },
                    headers={"User-Agent": UA},
                    timeout=30,
                )
                if r.status_code == 429:
                    time.sleep(2 * (attempt + 1))
                    continue
                q = r.json().get("query", {})
                alias = {t: t for t in batch}
                for key in ("normalized", "redirects"):
                    for m in q.get(key, []) or []:
                        src, dst = m["from"], m["to"]
                        for orig, cur in list(alias.items()):
                            if cur == src:
                                alias[orig] = dst
                res_info = {
                    p["title"]: (str(p["pageid"]), p["title"])
                    for p in (q.get("pages") or {}).values()
                    if "pageid" in p
                }
                return {
                    orig: res_info[res]
                    for orig, res in alias.items()
                    if res in res_info
                }
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return {}

    t2p = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(fetch_wp, uniq_titles[i : i + API_BATCH])
            for i in range(0, len(uniq_titles), API_BATCH)
        ]
        for f in as_completed(futs):
            t2p.update(f.result())

    result = {}
    for qid in uniq:
        t = q2t.get(qid)
        pid, rt = t2p.get(t, (None, t)) if t else (None, None)
        result[qid] = {"title": t, "resolved_title": rt, "pageid": pid}
    _write_json(path, result)
    return result


# --------------------------------------------------------------------------------------
# Step 3. WikiVideoQA 200k KB titles (single-stream HTTP Range + zlib inflate from ZIP)
# --------------------------------------------------------------------------------------
def load_kb_200k_titles() -> dict[str, str]:
    """Return {qid: wikipedia_title} for all ~199,973 entities in WikiVideoQA 200k KB."""
    path = os.path.join(CACHE, "kb_200k_titles.json")
    cached = _read_json(path)
    if cached is not None:
        return cached

    rf = _HTTPRangeFile(WVQA_KB_ZIP_URL)
    with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=131072)) as zf:
        zinfo = zf.getinfo(WVQA_KB_200K_ENTRY)
        lh_off = zinfo.header_offset
        comp_size = zinfo.compress_size
        comp_type = zinfo.compress_type

    hdr = requests.get(
        rf.url,
        headers={"Range": f"bytes={lh_off}-{lh_off + 255}", "User-Agent": UA},
        timeout=30,
    ).content
    _, _, _, _, _, _, _, _, _, fn_len, ex_len = struct.unpack_from(
        "<IHHHHHIIIHH", hdr, 0
    )
    data_start = lh_off + 30 + fn_len + ex_len
    data_end = data_start + comp_size - 1

    pat = re.compile(
        rb'^\s*,?\s*"(Q\d+)"\s*:\s*\{"wikidata_id"\s*:\s*"Q\d+"\s*,\s*"wikipedia_title"\s*:\s*("(?:[^"\\]|\\.)*")'
    )
    qid_to_title: dict[str, str] = {}
    decomp = (
        zlib.decompressobj(-zlib.MAX_WBITS)
        if comp_type == zipfile.ZIP_DEFLATED
        else None
    )
    rem = b""
    with requests.get(
        rf.url,
        headers={"Range": f"bytes={data_start}-{data_end}", "User-Agent": UA},
        stream=True,
        timeout=180,
    ) as r:
        r.raise_for_status()
        for chunk in r.iter_content(chunk_size=1 << 20):
            if not chunk:
                continue
            raw = decomp.decompress(chunk) if decomp else chunk
            parts = (rem + raw).split(b"\n")
            rem = parts.pop()
            for line in parts:
                m = pat.match(line)
                if m:
                    qid_to_title[m.group(1).decode("ascii")] = json.loads(
                        m.group(2).decode("utf-8")
                    )
    if decomp:
        rem += decomp.flush()
    for line in rem.split(b"\n"):
        m = pat.match(line)
        if m:
            qid_to_title[m.group(1).decode("ascii")] = json.loads(
                m.group(2).decode("utf-8")
            )

    _write_json(path, qid_to_title)
    return qid_to_title


# --------------------------------------------------------------------------------------
# Step 4. Extract wiki-ss-corpus top-500-word `text` for matched target documents only
# --------------------------------------------------------------------------------------
def load_matched_wiki_ss_texts(target_docids: set[str]) -> dict[str, str]:
    """Fetch `text` (top 500 words rendered in the screenshot) for target_docids only."""
    path = os.path.join(CACHE, "wiki_ss_matched_texts.json")
    cached = _read_json(path)
    if cached is not None and all(d in cached for d in target_docids):
        return cached

    def _extract_shard(idx: int):
        url = (
            f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/main/"
            f"train/data-{idx:05d}-of-{CORPUS_NUM_SHARDS:05d}.arrow"
        )
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA})
        for attempt in range(5):
            try:
                r0 = sess.head(url, allow_redirects=True, timeout=30)
                r0.raise_for_status()
                cdn, size = r0.url, int(r0.headers["Content-Length"])

                def fetch(s: int, l: int) -> bytes:
                    if l <= 0:
                        return b""
                    r = sess.get(
                        cdn, headers={"Range": f"bytes={s}-{s + l - 1}"}, timeout=30
                    )
                    r.raise_for_status()
                    return r.content

                pos, found = 0, {}
                while pos < size:
                    hdr = fetch(pos, 1536)
                    cont, mlen = struct.unpack_from("<ii", hdr, 0)
                    if cont == 0 or mlen == 0:
                        break
                    if len(hdr) < 8 + mlen:
                        hdr = fetch(pos, 8 + mlen)
                    ht, bl, nrows, bufs = _parse_arrow_rb_fb(hdr[8 : 8 + mlen])
                    bs = pos + 8 + mlen
                    if bs % 8:
                        bs += 8 - (bs % 8)
                    if ht == 3:
                        b_off, b_dat = bufs[8], bufs[9]
                        chunk = fetch(bs + b_off[0], b_dat[0] + b_dat[1] - b_off[0])
                        offs = struct.unpack(f"<{nrows + 1}i", chunk[: b_off[1]])
                        dat = chunk[b_dat[0] - b_off[0] :]
                        hits = []
                        for i in range(nrows):
                            d = dat[offs[i] : offs[i + 1]].decode("utf-8", "replace")
                            if d in target_docids:
                                hits.append((i, d))
                        if hits:
                            raw_toff = fetch(bs + bufs[11][0], bufs[11][1])
                            toffs = struct.unpack(f"<{nrows + 1}i", raw_toff)
                            for i, d in hits:
                                ts, te = toffs[i], toffs[i + 1]
                                found[d] = fetch(bs + bufs[12][0] + ts, te - ts).decode(
                                    "utf-8", "replace"
                                )
                    pos = bs + bl
                    if pos % 8:
                        pos += 8 - (pos % 8)
                return found
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    out: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(_extract_shard, i) for i in range(CORPUS_NUM_SHARDS)]
        for f in as_completed(futs):
            out.update(f.result())
    _write_json(path, out)
    return out


# --------------------------------------------------------------------------------------
# Step 5. Detect videos embedded on target Wikipedia pages (anti-frame-overlap check)
# --------------------------------------------------------------------------------------
def sweep_page_embedded_videos(titles: list[str]) -> dict[str, list[str]]:
    """Return {resolved_title: [normalized_video_filename, ...]} via Wikipedia prop=images."""
    path = os.path.join(CACHE, "page_embedded_videos.json")
    cached = _read_json(path)
    if cached is not None:
        return cached

    uniq = sorted(set(t for t in titles if t))

    def _sweep(batch):
        out: dict[str, set[str]] = defaultdict(set)
        cont: dict = {}
        rev = {t: {t} for t in batch}
        for attempt in range(5):
            try:
                while True:
                    r = requests.post(
                        WIKI_API,
                        data={
                            "action": "query",
                            "prop": "images",
                            "imlimit": "max",
                            "redirects": "1",
                            "titles": "|".join(batch),
                            "format": "json",
                            **cont,
                        },
                        headers={"User-Agent": UA},
                        timeout=30,
                    )
                    d = r.json()
                    q = d.get("query", {})
                    for key in ("normalized", "redirects"):
                        for m in q.get(key, []) or []:
                            rev.setdefault(m["to"], set()).update(
                                rev.get(m["from"], {m["from"]})
                            )
                    for p in (q.get("pages") or {}).values():
                        pt = p.get("title")
                        for im in p.get("images") or []:
                            fn = im.get("title", "")
                            if fn.lower().endswith(EMBED_VIDEO_EXT):
                                bare = fn.split(":", 1)[-1].replace(" ", "_").lower()
                                for orig in rev.get(pt, {pt}):
                                    out[orig].add(bare)
                    if "continue" in d:
                        cont = d["continue"]
                    else:
                        break
                return {k: sorted(v) for k, v in out.items()}
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return {}

    page_vids: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(_sweep, uniq[i : i + API_BATCH])
            for i in range(0, len(uniq), API_BATCH)
        ]
        for f in as_completed(futs):
            page_vids.update(f.result())
    _write_json(path, page_vids)
    return page_vids


# --------------------------------------------------------------------------------------
# Step 6. Filter queries, assemble corpus (200k KB INTERSECT wiki-ss-corpus), build qrels
# --------------------------------------------------------------------------------------
def _evidence_match(
    evidence: str, norm_doc: str, doc_tokens: set[str]
) -> tuple[bool, bool]:
    nev = _norm_text(evidence)
    if not nev or not norm_doc:
        return False, False
    if nev in norm_doc:
        return True, True
    toks = nev.split()
    if len(toks) <= 3:
        return False, all(w in doc_tokens for w in toks)
    cov = sum(1 for w in toks if w in doc_tokens) / len(toks)
    hit4 = any(" ".join(toks[i : i + 4]) in norm_doc for i in range(len(toks) - 3))
    return False, (cov >= EVIDENCE_MIN_TOKEN_COV and hit4)


def build(
    wiki_ss_meta: dict[str, list[str]],
    wvqa_rows: list[dict],
    wvqa_entities: dict[str, dict],
    kb_200k_titles: dict[str, str],
    matched_texts: dict[str, str],
    page_embedded: dict[str, list[str]],
    *,
    all_qas: bool = False,
    multi_entity_only: bool = False,
):
    docids = wiki_ss_meta["docids"]
    titles = wiki_ss_meta["titles"]
    pid_to_row = {d: i for i, d in enumerate(docids)}
    ltitle_to_row = {t.lower(): i for i, t in enumerate(titles)}

    qid_to_row: dict[str, int] = {}
    for qid, info in wvqa_entities.items():
        pid, t, rt = info.get("pageid"), info.get("title"), info.get("resolved_title")
        if pid in pid_to_row:
            qid_to_row[qid] = pid_to_row[pid]
        elif rt and rt.lower() in ltitle_to_row:
            qid_to_row[qid] = ltitle_to_row[rt.lower()]
        elif t and t.lower() in ltitle_to_row:
            qid_to_row[qid] = ltitle_to_row[t.lower()]

    norm_texts = {d: _norm_text(t) for d, t in matched_texts.items()}
    token_sets = {d: set(nt.split()) for d, nt in norm_texts.items()}
    undecodable = set(_read_json(UNDECODABLE_CACHE, []) or [])

    funnel: dict[str, dict[str, int]] = {}

    def record_stage(name: str, items: list[dict]):
        funnel[name] = {
            "qas": len(items),
            "videos": len({r["split_video_id"] for r in items}),
            "entities": len({r["qid"] for r in items}),
            "video_doc_pairs": len(
                {(r["split_video_id"], r["_row_idx"]) for r in items if "_row_idx" in r}
            ),
        }

    record_stage("0_raw_wikivideoqa", wvqa_rows)

    s1 = []
    for r in wvqa_rows:
        if r["qid"] in qid_to_row:
            row_idx = qid_to_row[r["qid"]]
            s1.append(
                {
                    **r,
                    "_row_idx": row_idx,
                    "_docid": docids[row_idx],
                    "_wiki_title": titles[row_idx],
                }
            )
    record_stage("1_in_wiki_ss_corpus", s1)

    s2 = [r for r in s1 if _video_filename(r["video_url"]).endswith(VIDEO_EXT)]
    record_stage("2_webm_only", s2)

    s3 = []
    for r in s2:
        vm = r.get("video_metadata") or {}
        dur = vm.get("benchmark_duration_seconds")
        sz = vm.get("source_size_bytes")
        if (
            isinstance(dur, (int, float))
            and VIDEO_MIN_SEC <= dur <= VIDEO_MAX_SEC
            and isinstance(sz, int)
            and 0 < sz <= VIDEO_MAX_BYTES
        ):
            s3.append({**r, "_dur": float(dur), "_size_bytes": sz})
    record_stage("3_duration_10_180s_and_le_100mb", s3)

    s4 = []
    for r in s3:
        vfile = _video_filename(r["video_url"])
        vstem = vfile.rsplit(".", 1)[0]
        rt = wvqa_entities[r["qid"]].get("resolved_title")
        pv = set(page_embedded.get(rt, ()))
        if vfile in pv or any(vstem in p or p.rsplit(".", 1)[0] in vstem for p in pv):
            continue
        s4.append(r)
    record_stage("4_not_embedded_on_target_page", s4)

    s5 = []
    for r in s4:
        d = r["_docid"]
        exact, ok = _evidence_match(
            r["evidence"], norm_texts.get(d, ""), token_sets.get(d, set())
        )
        if ok:
            s5.append({**r, "_ev_exact": exact})
    record_stage("5_evidence_in_screenshot_text", s5)

    s6 = [r for r in s5 if not VISUAL_ONLY_RE.search(r["question"])]
    record_stage("6_non_visual_appearance_question", s6)

    s7 = (
        [r for r in s6 if _video_filename(r["video_url"]) not in undecodable]
        if undecodable
        else s6
    )
    record_stage("7_decodable", s7)

    vid_to_docs: dict[str, set[int]] = defaultdict(set)
    for r in s7:
        vid_to_docs[r["split_video_id"]].add(r["_row_idx"])
    multi_entity_vids = {v for v, ds in vid_to_docs.items() if len(ds) >= 2}

    pool = (
        [r for r in s7 if r["split_video_id"] in multi_entity_vids]
        if multi_entity_only
        else s7
    )

    selected: list[dict] = []
    if all_qas:
        seen_vq = set()
        for r in sorted(pool, key=lambda x: x["sample_id"]):
            key = (r["split_video_id"], r["question"].strip().lower())
            if key not in seen_vq:
                seen_vq.add(key)
                selected.append(r)
    else:
        by_pair: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for r in pool:
            by_pair[(r["split_video_id"], r["_row_idx"])].append(r)
        used_q_per_vid: dict[str, set[str]] = defaultdict(set)
        for vid, row_idx in sorted(by_pair):
            cands = sorted(
                by_pair[(vid, row_idx)],
                key=lambda x: (not x["_ev_exact"], x["sample_id"]),
            )
            chosen = next(
                (
                    c
                    for c in cands
                    if c["question"].strip().lower() not in used_q_per_vid[vid]
                ),
                cands[0],
            )
            used_q_per_vid[vid].add(chosen["question"].strip().lower())
            selected.append(chosen)

    queries: dict[str, dict] = {}
    qrels: dict[str, dict[str, int]] = {}
    gold_row_idxs: set[int] = set()
    selected_row_idxs = {r["_row_idx"] for r in selected}
    for r in selected:
        if r["sample_id"] in EXCLUDED_SAMPLE_IDS:
            continue
        qid_str = r["sample_id"]
        doc_row_str = str(r["_row_idx"])
        gold_row_idxs.add(r["_row_idx"])
        vid = r["split_video_id"]
        queries[qid_str] = {
            "sample_id": qid_str,
            "split_video_id": vid,
            "orig_split": r["split"],
            "video_url": r["video_url"],
            "video_file": _video_filename(r["video_url"]),
            "commons_file_page_url": (r.get("video_metadata") or {}).get(
                "commons_file_page_url"
            ),
            "duration": r["_dur"],
            "source_size_bytes": r["_size_bytes"],
            "question": r["question"],
            "answer": r["answer"],
            "evidence": r["evidence"],
            "evidence_exact_in_ss": r["_ev_exact"],
            "qid": r["qid"],
            "target_doc_id": doc_row_str,
            "target_wiki_pageid": r["_docid"],
            "target_title": r["_wiki_title"],
            "video_complexity_label": r["video_complexity_label"],
            "is_multi_entity_video": vid in multi_entity_vids,
            "num_entities_in_video": len(vid_to_docs[vid]),
        }
        qrels[qid_str] = {doc_row_str: 1}

    kb_200k_matched_rows: set[int] = set()
    for qid, wtitle in kb_200k_titles.items():
        if qid in qid_to_row:
            kb_200k_matched_rows.add(qid_to_row[qid])
        elif wtitle:
            row = ltitle_to_row.get(wtitle.lower())
            if row is not None:
                kb_200k_matched_rows.add(row)

    corpus_row_idxs = sorted(kb_200k_matched_rows | selected_row_idxs)
    corpus = {str(i): titles[i] for i in corpus_row_idxs}

    me_queries = sum(1 for q in queries.values() if q["is_multi_entity_video"])
    me_vids_final = len(
        {q["split_video_id"] for q in queries.values() if q["is_multi_entity_video"]}
    )
    hard_queries = sum(
        1 for q in queries.values() if q["video_complexity_label"] == "hard"
    )

    stats = {
        "queries": len(queries),
        "unique_videos": len({q["split_video_id"] for q in queries.values()}),
        "qrels_rows": sum(len(d) for d in qrels.values()),
        "gold_docs": len(gold_row_idxs),
        "corpus": len(corpus),
        "kb_200k_total_entities": len(kb_200k_titles),
        "kb_200k_intersect_wiki_ss": len(kb_200k_matched_rows),
        "distractor_docs": len(corpus_row_idxs) - len(gold_row_idxs),
        "multi_entity_videos": me_vids_final,
        "multi_entity_queries": me_queries,
        "single_entity_queries": len(queries) - me_queries,
        "hard_complexity_queries": hard_queries,
        "exact_evidence_queries": sum(
            1 for q in queries.values() if q["evidence_exact_in_ss"]
        ),
        "by_orig_split": {
            sp: sum(1 for q in queries.values() if q["orig_split"] == sp)
            for sp in ("train", "validation", "test")
        },
        "funnel": funnel,
    }
    return queries, corpus, qrels, stats


# --------------------------------------------------------------------------------------
# Step 7. Emit mapping files
# --------------------------------------------------------------------------------------
def _qrels_rows(qrels: dict[str, dict[str, int]]) -> Iterator[dict]:
    for qid in sorted(qrels):
        for did, score in sorted(qrels[qid].items(), key=lambda kv: int(kv[0])):
            yield {"query-id": qid, "corpus-id": did, "score": score}


def emit(queries, corpus, qrels, stats, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    _write_json(
        os.path.join(out_dir, "corpus_docids.json"),
        {"num_docs": len(corpus), "doc_ids": sorted(corpus, key=int)},
    )
    _write_json(os.path.join(out_dir, "corpus_titles.json"), corpus)
    _write_json(os.path.join(out_dir, "queries.json"), queries)
    _write_json(os.path.join(out_dir, "qrels.json"), qrels)
    with open(os.path.join(out_dir, "qrels_mteb.jsonl"), "w", encoding="utf-8") as f:
        for row in _qrels_rows(qrels):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_json(os.path.join(out_dir, "stats.json"), stats)

    for k, v in stats.items():
        if isinstance(v, int):
            print(f"{k:32s} = {v:,}")
    drift = {k: (stats[k], v) for k, v in EXPECTED.items() if stats.get(k) != v}
    if drift:
        print(f"NOTE: stats differ from reference (got, expected): {drift}")


# --------------------------------------------------------------------------------------
# Step 8. Materialize query videos (with torchcodec verification) & corpus screenshots
# --------------------------------------------------------------------------------------
def materialize_query_videos(queries: dict[str, dict], out_dir: str) -> dict[str, str]:
    """Download unique query videos and verify each with torchcodec. Updates undecodable cache."""
    from torchcodec.decoders import VideoDecoder

    vids_dir = os.path.join(out_dir, "videos")
    os.makedirs(vids_dir, exist_ok=True)

    verified: dict[str, str] = _read_json(VERIFIED_CACHE, {}) or {}
    items_map = {
        q["split_video_id"]: (q["split_video_id"], q["video_url"], q["video_file"])
        for q in queries.values()
    }
    todo = [
        it
        for vid, it in sorted(items_map.items())
        if not (vid in verified and os.path.exists(verified[vid]))
    ]

    def _ensure_vp8_vp9(path: str) -> None:
        """Re-encode non-VP8/VP9 (e.g. AV1) .webm streams to VP9 for FFmpeg 4+ compatibility."""
        codec = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=nw=1:nk=1",
                path,
            ],
            text=True,
        ).strip()
        if codec in ("vp8", "vp9"):
            return
        tmp_vp9 = path + ".vp9.webm"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            path,
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "32",
            "-b:v",
            "0",
            "-row-mt",
            "1",
            "-cpu-used",
            "4",
            "-threads",
            "8",
            "-c:a",
            "copy",
            tmp_vp9,
        ]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode != 0:
            cmd[-3] = "libopus"
            subprocess.run(
                cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        os.replace(tmp_vp9, path)

    def _verify(path: str) -> bool:
        try:
            from mteb._content_hashes import hash_video

            _ensure_vp8_vp9(path)
            dec = VideoDecoder(path)
            m = dec.metadata
            if (
                not m.width
                or not m.height
                or m.width < 64
                or m.height < 64
                or not m.duration_seconds
            ):
                return False
            _ = hash_video(dec)
            return True
        except Exception:
            return False

    def _dl_one(item: tuple[str, str, str]):
        vid, url, vfile = item
        dest = os.path.join(vids_dir, f"{vid[:12]}_{_safe_name(vfile)}")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            if _verify(dest):
                return vid, vfile, dest, True
            os.remove(dest)
        tmp = dest + ".part"
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA})
        for attempt in range(5):
            try:
                with sess.get(url, stream=True, timeout=180) as r:
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    if r.status_code == 404:
                        return vid, vfile, dest, False
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            if chunk:
                                f.write(chunk)
                os.replace(tmp, dest)
                if _verify(dest):
                    return vid, vfile, dest, True
                os.remove(dest)
                return vid, vfile, dest, False
            except Exception:
                if os.path.exists(tmp):
                    os.remove(tmp)
                time.sleep(2.0 * (attempt + 1))
        return vid, vfile, dest, False

    failed: set[str] = set()
    if todo:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for vid, vfile, dest, ok in ex.map(_dl_one, todo):
                if ok:
                    verified[vid] = dest
                else:
                    failed.add(vfile)
        _write_json(VERIFIED_CACHE, verified)
        if failed:
            existing = set(_read_json(UNDECODABLE_CACHE, []) or [])
            _write_json(UNDECODABLE_CACHE, sorted(existing | failed))
    return verified


def materialize_corpus_parquet(
    wiki_ss_meta: dict[str, list[str]], corpus_docids: list[str], out_dir: str
) -> list[str]:
    """Extract only the wanted corpus screenshots via Arrow IPC HTTP Range into Parquet shards."""
    corpus_dir = os.path.join(out_dir, "hub_staging", "corpus")
    os.makedirs(corpus_dir, exist_ok=True)
    docids = wiki_ss_meta["docids"]
    wanted_docid_to_row = {docids[int(r)]: r for r in corpus_docids}

    def _extract_shard(idx: int):
        url = (
            f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/main/"
            f"train/data-{idx:05d}-of-{CORPUS_NUM_SHARDS:05d}.arrow"
        )
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA})
        for attempt in range(5):
            try:
                r0 = sess.head(url, allow_redirects=True, timeout=30)
                r0.raise_for_status()
                cdn, size = r0.url, int(r0.headers["Content-Length"])

                def fetch(s: int, l: int) -> bytes:
                    if l <= 0:
                        return b""
                    r = sess.get(
                        cdn, headers={"Range": f"bytes={s}-{s + l - 1}"}, timeout=60
                    )
                    r.raise_for_status()
                    return r.content

                pos, records = 0, []
                while pos < size:
                    hdr = fetch(pos, 1536)
                    cont, mlen = struct.unpack_from("<ii", hdr, 0)
                    if cont == 0 or mlen == 0:
                        break
                    if len(hdr) < 8 + mlen:
                        hdr = fetch(pos, 8 + mlen)
                    ht, bl, nrows, bufs = _parse_arrow_rb_fb(hdr[8 : 8 + mlen])
                    bs = pos + 8 + mlen
                    if bs % 8:
                        bs += 8 - (bs % 8)
                    if ht == 3:
                        b_off, b_dat = bufs[8], bufs[9]
                        chunk = fetch(bs + b_off[0], b_dat[0] + b_dat[1] - b_off[0])
                        offs = struct.unpack(f"<{nrows + 1}i", chunk[: b_off[1]])
                        dat = chunk[b_dat[0] - b_off[0] :]
                        hits = [
                            (i, wanted_docid_to_row[d])
                            for i in range(nrows)
                            if (
                                d := dat[offs[i] : offs[i + 1]].decode(
                                    "utf-8", "replace"
                                )
                            )
                            in wanted_docid_to_row
                        ]
                        if hits:
                            ioffs = struct.unpack(
                                f"<{nrows + 1}i", fetch(bs + bufs[2][0], bufs[2][1])
                            )
                            spans: list[
                                tuple[int, int, list[tuple[int, str, int, int]]]
                            ] = []
                            for i, row_id in hits:
                                s_i, e_i = ioffs[i], ioffs[i + 1]
                                if (
                                    spans
                                    and s_i - spans[-1][1] <= 131072
                                    and (e_i - spans[-1][0]) <= 8 * 1024 * 1024
                                ):
                                    spans[-1] = (
                                        spans[-1][0],
                                        e_i,
                                        spans[-1][2] + [(i, row_id, s_i, e_i)],
                                    )
                                else:
                                    spans.append((s_i, e_i, [(i, row_id, s_i, e_i)]))
                            img_base = bs + bufs[3][0]
                            for sp_s, sp_e, items in spans:
                                blob = fetch(img_base + sp_s, sp_e - sp_s)
                                for _, row_id, s_i, e_i in items:
                                    records.append(
                                        (row_id, blob[s_i - sp_s : e_i - sp_s])
                                    )
                    pos = bs + bl
                    if pos % 8:
                        pos += 8 - (pos % 8)
                return idx, records
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))

    groups = [
        list(range(start, min(start + SHARDS_PER_CORPUS_GROUP, CORPUS_NUM_SHARDS)))
        for start in range(0, CORPUS_NUM_SHARDS, SHARDS_PER_CORPUS_GROUP)
    ]
    n_out = len(groups)
    feats = Features({"id": Value("string"), "image": Image()})
    shard_paths = []
    for g_idx, shard_indices in enumerate(groups):
        out_path = os.path.join(corpus_dir, f"test-{g_idx:05d}-of-{n_out:05d}.parquet")
        shard_paths.append(out_path)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            continue
        group_recs: dict[int, list[tuple[str, bytes]]] = {}
        with ThreadPoolExecutor(max_workers=16) as ex:
            for sidx, recs in ex.map(_extract_shard, shard_indices):
                group_recs[sidx] = recs
        ids, imgs = [], []
        for sidx in shard_indices:
            for row_id, b in group_recs[sidx]:
                ext = "png" if b[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
                ids.append(row_id)
                imgs.append({"bytes": b, "path": f"{row_id}.{ext}"})
        tmp_path = out_path + ".tmp"
        Dataset.from_dict({"id": ids, "image": imgs}, features=feats).to_parquet(
            tmp_path
        )
        os.replace(tmp_path, out_path)
    return shard_paths


def push_via_mteb(
    repo_id: str,
    queries: dict[str, dict],
    verified_videos: dict[str, str],
    corpus_shards: list[str],
    qrels: dict[str, dict[str, int]],
    private: bool = False,
    num_proc: int = 8,
):
    """Compute official MTEB descriptive stats, then push via AbsTaskRetrieval.push_dataset_to_hub."""
    import mteb

    # Raise open-FD soft limit so torchcodec can decode all query videos concurrently.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))

    ids, vpaths, texts = [], [], []
    for qid in sorted(queries):
        q = queries[qid]
        ids.append(qid)
        vpaths.append(verified_videos[q["split_video_id"]])
        texts.append(q["question"])
    queries_ds = Dataset.from_dict(
        {"id": ids, "video": vpaths, "text": texts}
    ).cast_column("video", Video())
    corpus_ds = load_dataset("parquet", data_files=sorted(corpus_shards), split="train")

    task = mteb.get_task("OmniWikiVT2IRetrieval")
    task.dataset = {
        "default": {
            "test": {
                "corpus": corpus_ds,
                "queries": queries_ds,
                "relevant_docs": qrels,
                "top_ranked": None,
            }
        }
    }
    task.data_loaded = True
    task.calculate_descriptive_statistics(overwrite_results=True, num_proc=num_proc)
    task.push_dataset_to_hub(repo_id, num_proc=num_proc, private=private)


def main():
    ap = argparse.ArgumentParser(
        description="Build the OmniWikiVT2IRetrieval dataset (video + text -> Wikipedia page screenshot)."
    )
    ap.add_argument(
        "--all-qas",
        action="store_true",
        help="keep all passing QAs instead of 1 per (video, doc).",
    )
    ap.add_argument(
        "--multi-entity-only",
        action="store_true",
        help="restrict queries to multi-entity videos.",
    )
    ap.add_argument(
        "--materialize",
        action="store_true",
        help="download/verify videos & extract corpus screenshots.",
    )
    ap.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=None,
        help="compute MTEB stats and push to Hub.",
    )
    ap.add_argument("--private", action="store_true", help="push Hub repo as private.")
    ap.add_argument(
        "--out-dir", default=OUT_DIR, help="output directory for local files."
    )
    args = ap.parse_args()

    wiki_ss_meta = load_wiki_ss_meta()
    wvqa_rows = load_wvqa_rows()
    wvqa_entities = resolve_wvqa_entities([r["qid"] for r in wvqa_rows])
    kb_200k_titles = load_kb_200k_titles()

    pid_set = set(wiki_ss_meta["docids"])
    lt_to_d = {
        t.lower(): d for d, t in zip(wiki_ss_meta["docids"], wiki_ss_meta["titles"])
    }
    matched_docids, matched_titles = set(), []
    for info in wvqa_entities.values():
        pid, t, rt = info.get("pageid"), info.get("title"), info.get("resolved_title")
        if pid in pid_set:
            matched_docids.add(pid)
            if rt:
                matched_titles.append(rt)
        elif rt and rt.lower() in lt_to_d:
            matched_docids.add(lt_to_d[rt.lower()])
            matched_titles.append(rt)
        elif t and t.lower() in lt_to_d:
            matched_docids.add(lt_to_d[t.lower()])
            if rt:
                matched_titles.append(rt)

    matched_texts = load_matched_wiki_ss_texts(matched_docids)
    page_embedded = sweep_page_embedded_videos(matched_titles)

    queries, corpus, qrels, stats = build(
        wiki_ss_meta,
        wvqa_rows,
        wvqa_entities,
        kb_200k_titles,
        matched_texts,
        page_embedded,
        all_qas=args.all_qas,
        multi_entity_only=args.multi_entity_only,
    )
    emit(queries, corpus, qrels, stats, out_dir=args.out_dir)

    if args.materialize or args.push_to_hub:
        verified_videos = materialize_query_videos(queries, args.out_dir)
        # Re-build after decodability verification so any newly discovered undecodable videos are excluded
        queries, corpus, qrels, stats = build(
            wiki_ss_meta,
            wvqa_rows,
            wvqa_entities,
            kb_200k_titles,
            matched_texts,
            page_embedded,
            all_qas=args.all_qas,
            multi_entity_only=args.multi_entity_only,
        )
        emit(queries, corpus, qrels, stats, out_dir=args.out_dir)
        corpus_shards = materialize_corpus_parquet(
            wiki_ss_meta, sorted(corpus, key=int), args.out_dir
        )
        if args.push_to_hub:
            push_via_mteb(
                args.push_to_hub,
                queries,
                verified_videos,
                corpus_shards,
                qrels,
                private=args.private,
            )


if __name__ == "__main__":
    main()
