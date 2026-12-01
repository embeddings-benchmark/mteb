"""Build ``mteb/MoisesDB`` for musical stem retrieval (audio + text -> audio).

Protocol of Riou et al., "Zero-shot musical stem retrieval with joint-embedding
predictive architectures" (ICASSP 2025, arXiv 2411.19806): every stem of every song is
a target. Its query is the full-length song without that stem (the sum of all other
stems, as the official MoisesDB loader mixes them) plus the stem's instrument label.
The corpus is every stem of every song, so a query must find the right part among the
stems of all songs.

MoisesDB has a few upload errors, which ``select`` removes: a stem uploaded twice within
a song is kept once (also in the mixes), a song whose stems are all identical to another
song's is dropped, and a song with fewer than 3 stems is dropped, since there each query
would be identical to the other stem. Digitally silent stems are left out as targets.

Source: MoisesDB (Pereira et al. 2023, arXiv 2307.15913), CC BY-NC-SA 4.0. It is only
distributed as one 88.8 GB ``moisesdb.zip`` behind a form at https://music.ai/research/,
which gives a download link valid for 7 days. The zip is read song by song with HTTP
range requests, so it never has to be stored whole; a local copy works too.

Changes to the audio: 24-bit stereo WAV is downmixed to mono and written as 16-bit
FLAC at 44.1 kHz, with one gain per song so that no stem or query clips. Labels are
MoisesDB's own: 38 instruments (``trackType``) in 11 categories (``stemName``).

Usage (pip install numpy soundfile requests datasets huggingface_hub tqdm):

    python scripts/data/moisesdb_stem_retrieval/create_data.py --url "$URL" --push
    python scripts/data/moisesdb_stem_retrieval/create_data.py --zip moisesdb.zip
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from datasets import Audio, Dataset, Value
from datasets.table import embed_table_storage
from huggingface_hub import HfApi, create_repo
from tqdm import tqdm

REPO_ID = "mteb/MoisesDB"
SR = 44100
SPLIT = "test"
SHARD_BYTES = 1_000_000_000
# A stem counts as active in a 1 s frame whose RMS is above this level.
ACTIVE_DBFS = -50.0


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP range requests."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block, self.pos = url, block, 0
        self.session = requests.Session()
        self.size = int(self._head().split("/")[-1])
        self._blocks: dict[int, bytes] = {}

    def _head(self) -> str:
        r = self.session.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        return r.headers["Content-Range"]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(8):
            try:
                r = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=300
                )
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    return r.content
                if r.status_code == 403:
                    raise RuntimeError("link rejected (403): it may have expired")
            except requests.RequestException:
                pass
            time.sleep(min(120, 5 * 2**attempt))
        raise RuntimeError(f"bytes {start}-{end} failed after retries")

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        if n >= self.block:
            data = self._get(self.pos, self.pos + n - 1)
        else:
            i = self.pos // self.block
            if i not in self._blocks:
                if len(self._blocks) > 32:
                    self._blocks.clear()
                start = i * self.block
                self._blocks[i] = self._get(
                    start, min(self.size, start + self.block) - 1
                )
            off = self.pos - i * self.block
            data = self._blocks[i][off : off + n]
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(source: str) -> zipfile.ZipFile:
    if source.startswith("http"):
        return zipfile.ZipFile(io.BufferedReader(RangeFile(source), 1 << 22))
    return zipfile.ZipFile(source)


def label(s: str) -> str:
    """'bass_guitar' -> 'bass guitar'; 'other_keys' -> 'other keys'."""
    return s.replace("_", " ")


def read_songs(zf: zipfile.ZipFile) -> dict[str, dict]:
    """Song id -> metadata with the path of every stem's WAV."""
    wavs = {Path(n).stem: n for n in zf.namelist() if n.endswith(".wav")}
    songs = {}
    for name in sorted(n for n in zf.namelist() if n.endswith("data.json")):
        meta = json.loads(zf.read(name))
        song_id = Path(name).parent.name
        stems = []
        for group in meta["stems"]:
            for t in group["tracks"]:
                stems.append(
                    {
                        "id": t["id"],
                        "path": wavs[t["id"]],
                        "instrument": label(t["trackType"]),
                        "category": label(group["stemName"]),
                        "has_bleed": t.get("has_bleed"),
                    }
                )
        songs[song_id] = {
            "artist": meta["artist"],
            "song": meta["song"],
            "genre": label(meta["genre"]),
            "stems": stems,
        }
    return songs


def active_fraction(x: np.ndarray) -> float:
    frames = x[: len(x) // SR * SR].reshape(-1, SR)
    if not len(frames):
        return 0.0
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(1) + 1e-20)
    return float((20 * np.log10(rms) > ACTIVE_DBFS).mean())


def build_song(source: str, song_id: str, song: dict, out: Path) -> list[dict]:
    """Write every stem of one song and its query (the song without it).

    A stem whose audio is identical to an earlier stem of the same song is a duplicated
    upload, so it is left out of the song (and of every mix) instead of doubling that
    part.
    """
    done = out / "records.json"
    if done.exists():
        records = json.loads(done.read_text())
        if all("md5" in r for r in records):
            return records
    zf = open_zip(source)
    tracks, records, first = [], [], {}
    for st in song["stems"]:
        x, sr = sf.read(io.BytesIO(zf.read(st["path"])), dtype="float32")
        assert sr == SR, (st["path"], sr)
        x = np.ascontiguousarray(x.mean(1) if x.ndim == 2 else x)
        md5 = hashlib.md5(x.tobytes()).hexdigest()
        rec = {
            "song_id": song_id,
            "id": st["id"],
            "instrument": st["instrument"],
            "category": st["category"],
            "has_bleed": st["has_bleed"],
            "md5": md5,
        }
        if md5 in first:
            rec.update(dropped="duplicate within song", duplicate_of=first[md5])
        else:
            first[md5] = st["id"]
            tracks.append(x)
        records.append(rec)
    kept = [r for r in records if "dropped" not in r]
    n = max(len(x) for x in tracks)
    stack = np.zeros((len(tracks), n), np.float32)
    for i, x in enumerate(tracks):
        stack[i, : len(x)] = x
    del tracks
    mix = stack.sum(0)
    peak = max(
        float(np.abs(stack).max()),
        max(float(np.abs(mix - s).max()) for s in stack),
    )
    gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0

    tmp = out.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for rec, x in zip(kept, stack):
        sf.write(tmp / f"{rec['id']}.flac", x * gain, SR, subtype="PCM_16")
        sf.write(tmp / f"q-{rec['id']}.flac", (mix - x) * gain, SR, subtype="PCM_16")
        rec.update(
            duration=round(n / SR, 2),
            active=round(active_fraction(x), 4),
            peak=round(float(np.abs(x).max()), 6),
        )
    (tmp / "records.json").write_text(json.dumps(records))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return records


def build(
    source: str, work: Path, workers: int, limit: int | None
) -> tuple[list, dict]:
    songs = read_songs(open_zip(source))
    print(f"{len(songs)} songs, {sum(len(s['stems']) for s in songs.values())} stems")
    ids = sorted(songs)[:limit]
    records = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {
            ex.submit(build_song, source, s, songs[s], work / "songs" / s): s
            for s in ids
        }
        for f in tqdm(as_completed(futs), total=len(futs), desc="songs"):
            records += f.result()
    return sorted(records, key=lambda r: (r["song_id"], r["id"])), {
        s: {k: songs[s][k] for k in ("artist", "song", "genre")} for s in ids
    }


CARD = """---
license: cc-by-nc-sa-4.0
pretty_name: MoisesDB stem retrieval (MTEB)
size_categories:
- 1K<n<10K
task_categories:
- audio-to-audio
tags:
- music
- stems
- mteb
extra_gated_prompt: >-
  MoisesDB is offered free of charge for non-commercial research use only, under the
  Creative Commons Attribution-NonCommercial-ShareAlike 4.0 license. By requesting
  access you agree to use this data only for non-commercial research.
configs:
- config_name: corpus
  data_files:
  - split: test
    path: corpus/test-*
- config_name: queries
  data_files:
  - split: test
    path: queries/test-*
- config_name: default
  data_files:
  - split: test
    path: data/test-*
---

# MoisesDB stem retrieval (MTEB)

Musical stem retrieval built from [MoisesDB](https://github.com/moises-ai/moises-db) for
[MTEB](https://github.com/embeddings-benchmark/mteb), following the protocol of
[Riou et al. (ICASSP 2025)](https://arxiv.org/abs/2411.19806): given a song with one stem
removed and the name of the missing instrument, find that stem among all {n_stems:,}
stems of the {n_songs} songs.

| config | rows | contents |
|---|---|---|
| `queries` | {n_queries:,} | `id`, `audio` (the full song without one stem), `text` (the stem's instrument, e.g. "bass guitar"), `category` (its category, e.g. "bass"), `song_id` |
| `corpus` | {n_stems:,} | `id`, `audio` (one stem), `instrument`, `category`, `has_bleed`, `song_id` |
| `default` | {n_queries:,} | `query-id`, `corpus-id`, `score` (1) |

`songs.json` maps `song_id` to artist, title and genre.

Audio is full length, mono, 16-bit FLAC at 44.1 kHz. The source's 24-bit stereo stems
were downmixed, and each song has one gain so nothing clips. A query is the sum of all
other stems of its song, as the official MoisesDB loader mixes them.
{dropped}
Build script: `scripts/data/moisesdb_stem_retrieval/create_data.py` in MTEB.

## License

CC BY-NC-SA 4.0, as MoisesDB: non-commercial research use only. Changes from the source:
stems downmixed to mono, re-encoded as 16-bit FLAC, gain-adjusted per song, and summed
into the query mixes.

## Citation

```bibtex
@misc{{pereira2023moisesdb,
  archiveprefix = {{arXiv}},
  author = {{Pereira, Igor and Ara{{\\'u}}jo, Felipe and Korzeniowski, Filip and Vogl, Richard}},
  eprint = {{2307.15913}},
  primaryclass = {{cs.SD}},
  title = {{Moisesdb: A dataset for source separation beyond 4-stems}},
  year = {{2023}},
}}
```
"""


def _write(ds: Dataset, d: Path, media_bytes: int = 0) -> None:
    """Write ``ds`` with its media embedded, in parquet shards of about 1 GB."""
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    num_shards = max(1, -(-media_bytes // SHARD_BYTES))
    for i in range(num_shards):
        shard = ds.shard(num_shards, i, contiguous=True)
        embedded = shard.with_format("arrow").map(embed_table_storage, batched=True)
        embedded.with_format(None).to_parquet(
            d / f"{SPLIT}-{i:05d}-of-{num_shards:05d}.parquet"
        )


DROP_TEXT = {
    "duplicate within song": "were uploaded twice within their song (kept once, also in the mixes)",
    "duplicate song": "belong to a second copy of a song (identical audio under another song id)",
    "fewer than 3 stems": "belong to a song with fewer than 3 stems, where each query would equal the other stem",
    "silent": "are digitally silent",
}


def select(records: list[dict], songs: dict) -> list[dict]:
    """Mark the stems to leave out (``dropped``) and return the kept ones."""
    by_song = collections.defaultdict(list)
    for r in records:
        if "dropped" not in r and r["peak"] == 0.0:
            r["dropped"] = "silent"
        by_song[r["song_id"]].append(r)
    seen: dict[tuple, str] = {}
    for song_id in sorted(by_song):
        live = [r for r in by_song[song_id] if "dropped" not in r]
        sig = tuple(sorted(r["md5"] for r in live))
        if sig in seen:
            reason, extra = "duplicate song", {"duplicate_of": seen[sig]}
        elif len(live) < 3:
            reason, extra = "fewer than 3 stems", {}
        else:
            seen[sig] = song_id
            continue
        songs[song_id]["dropped"] = reason
        for r in live:
            r.update(dropped=reason, **extra)
    kept = [r for r in records if "dropped" not in r]
    owners = collections.defaultdict(list)
    for r in kept:
        owners[r["md5"]].append(r["id"])
    shared = [v for v in owners.values() if len(v) > 1]
    assert not shared, f"identical stems left in different songs: {shared}"
    return kept


def package(records: list[dict], songs: dict, work: Path, out: Path) -> None:
    kept = select(records, songs)
    stem_file = {
        r["id"]: str(work / "songs" / r["song_id"] / f"{r['id']}.flac") for r in kept
    }
    query_file = {
        r["id"]: str(work / "songs" / r["song_id"] / f"q-{r['id']}.flac") for r in kept
    }
    corpus = (
        Dataset.from_dict(
            {
                "id": [r["id"] for r in kept],
                "audio": [stem_file[r["id"]] for r in kept],
                "instrument": [r["instrument"] for r in kept],
                "category": [r["category"] for r in kept],
                "has_bleed": [r["has_bleed"] for r in kept],
                "song_id": [r["song_id"] for r in kept],
            }
        )
        .cast_column("audio", Audio())
        .cast_column("has_bleed", Value("bool"))
    )
    queries = Dataset.from_dict(
        {
            "id": [f"q-{r['id']}" for r in kept],
            "audio": [query_file[r["id"]] for r in kept],
            "text": [r["instrument"] for r in kept],
            "category": [r["category"] for r in kept],
            "song_id": [r["song_id"] for r in kept],
        }
    ).cast_column("audio", Audio())
    qrels = Dataset.from_dict(
        {
            "query-id": [f"q-{r['id']}" for r in kept],
            "corpus-id": [r["id"] for r in kept],
            "score": [1] * len(kept),
        }
    ).cast_column("score", Value("int32"))
    _write(
        corpus, out / "corpus", sum(Path(p).stat().st_size for p in stem_file.values())
    )
    _write(
        queries,
        out / "queries",
        sum(Path(p).stat().st_size for p in query_file.values()),
    )
    _write(qrels, out / "data")
    (out / "songs.json").write_text(json.dumps(songs, indent=1, ensure_ascii=False))
    (out / "stems.json").write_text(json.dumps(records, indent=1))
    reasons = collections.Counter(r["dropped"] for r in records if "dropped" in r)
    dropped = ""
    if reasons:
        parts = [f"{n} {DROP_TEXT[k]}" for k, n in reasons.most_common()]
        dropped = (
            f"\n{sum(reasons.values())} of MoisesDB's {len(records):,} stems are left out "
            f"(listed with the reason in `stems.json`): {'; '.join(parts)}.\n"
        )
    n_songs = len({r["song_id"] for r in kept})
    (out / "README.md").write_text(
        CARD.format(
            n_stems=len(kept), n_queries=len(kept), n_songs=n_songs, dropped=dropped
        )
    )
    print(
        f"wrote {out}: {len(kept)} stems from {n_songs} songs; left out: {dict(reasons)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="download link of moisesdb.zip from music.ai")
    src.add_argument("--zip", help="local copy of moisesdb.zip")
    ap.add_argument("--work", default="work/moisesdb")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first N songs (for testing)")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    work = Path(args.work)
    records, songs = build(args.url or args.zip, work, args.workers, args.limit)
    out = work / "hf"
    package(records, songs, work, out)

    if args.push:
        # Gated with automatic approval, mirroring the source's download form.
        create_repo(REPO_ID, repo_type="dataset", exist_ok=True)
        api = HfApi()
        api.update_repo_settings(REPO_ID, repo_type="dataset", gated="auto")
        api.upload_large_folder(
            folder_path=str(out), repo_id=REPO_ID, repo_type="dataset"
        )
        local = {p.relative_to(out).as_posix() for p in out.glob("*/*.parquet")}
        stale = [
            f
            for f in api.list_repo_files(REPO_ID, repo_type="dataset")
            if f.endswith(".parquet") and f not in local
        ]
        if stale:
            api.delete_files(REPO_ID, stale, repo_type="dataset")
        print(f"{REPO_ID} revision: {api.dataset_info(REPO_ID).sha}")


if __name__ == "__main__":
    main()
