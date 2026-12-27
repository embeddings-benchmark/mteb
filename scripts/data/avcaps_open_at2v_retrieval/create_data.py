"""Build AVCapsOpenAT2VRetrieval from AVCaps.

Query: a clip's soundtrack and one crowdsourced visual caption (written with the sound off).
Target: the silent video of the same clip.

1. Download AVCaps and unzip the clips.
2. Look up each clip's licence, owner and title on Flickr (oEmbed). The AVCaps clip id is the Flickr video id.
3. Keep clips of at least 30 s whose Flickr licence is CC BY, BY-SA, BY-NC or BY-NC-SA. The media are cut and
   re-encoded, so NoDerivs clips are left out, as are All Rights Reserved, deleted and private ones.
4. Cut every clip to its first 30 s: silent H.264 video (short side at most 360 px) and the soundtrack as
   16 kHz mono FLAC of exactly 480,000 samples. Equal lengths mean duration gives no signal; 30 s keeps 1,588 of
   AVCaps' 2,061 clips, and a shorter cut would keep more clips but give less sound per query.
5. Drop clips with an all-zero soundtrack and exact duplicates (the lowest id is kept).
6. Write queries, corpus, qrels and a metadata config with the attribution.

All three AVCaps splits are used, because the test split alone has only 79 eligible clips; the task is zero-shot.

The caption is drawn with a per-clip seed among the clip's visual captions of at least 4 words, which skips
one-phrase captions with no scene detail (in AVCaps only "A birthday celebration." is that short). One audio caption
is drawn the same way and kept in the metadata only. Downloads, lookups and encodes are cached in the work dir.
Needs ffmpeg with libx264 on the PATH and about 22 GB of free disk.

    python scripts/data/avcaps_open_at2v_retrieval/create_data.py --work-dir work --out-dir AVCapsOpenAT2VRetrieval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, Features, Value, Video
from huggingface_hub import snapshot_download

AVCAPS_REVISION = "7a17eb6cfe7d7ef149384651c930cd4153ebcf43"
SPLITS = ("test", "val", "train")
WINDOW = 30.0  # seconds
SR = 16000
OPEN_LICENCE = re.compile(r"creativecommons\.org/licenses/(by|by-sa|by-nc|by-nc-sa)/")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
OEMBED = "https://www.flickr.com/services/oembed/?format=json&url=https%3A%2F%2Fwww.flickr.com%2Fphotos%2Fx%2F{}%2F"
OEMBED_FIELDS = (
    "title",
    "author_name",
    "author_url",
    "web_page",
    "license",
    "license_url",
)
SCALE = (
    "scale='if(lt(iw,ih),min(360,iw),-2)':'if(lt(iw,ih),-2,min(360,ih))',"
    "scale=trunc(iw/2)*2:trunc(ih/2)*2"
)
VIDEO_OPTS = f"-an -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p -vf {SCALE} -movflags +faststart".split()
AUDIO_OPTS = (
    f"-vn -ac 1 -ar {SR} -af apad=whole_dur={WINDOW} -t {WINDOW} -c:a flac".split()
)
# stream copy without container and stream tags (language, handler, camera comments) or chapters
STRIP_OPTS = (
    "-map 0:v:0 -c copy -dn -map_metadata -1 -map_metadata:s:v -1 -map_chapters -1 "
    "-fflags +bitexact -movflags +faststart"
).split()


def ffmpeg(*args: object) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def fetch_avcaps(work: Path) -> None:
    src = work / "avcaps"
    if not (src / "train_captions.json").exists():
        snapshot_download(
            "TUT-ARG/AVCaps",
            repo_type="dataset",
            revision=AVCAPS_REVISION,
            local_dir=src,
        )
    for split in SPLITS:
        if not (work / "videos" / f"{split}_videos").exists():
            with zipfile.ZipFile(src / f"{split}_videos.zip") as z:
                z.extractall(work / "videos")


def durations(work: Path, clips: list[tuple[str, str]]) -> dict[str, float]:
    cache = work / "durations.json"
    dur = json.loads(cache.read_text()) if cache.exists() else {}
    for cid, split in clips:
        if cid not in dur:
            path = work / "videos" / f"{split}_videos" / f"{cid}.mp4"
            out = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "csv=p=0",
                    path,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            dur[cid] = float(out.stdout)
    cache.write_text(json.dumps(dur))
    return dur


def oembed(cid: str) -> dict:
    """Flickr's oEmbed record of a clip. A 4xx other than 429 means the clip is deleted or not public."""
    rec = {"flickr_id": cid}
    for attempt in range(5):
        req = urllib.request.Request(
            OEMBED.format(cid), headers={"User-Agent": "mteb-dataset-builder"}
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                j = json.load(resp)
            rec["status"] = 200
            rec.update({k: j.get(k) for k in OEMBED_FIELDS})
            return rec
        except urllib.error.HTTPError as e:
            rec["status"] = e.code
            if e.code < 500 and e.code != 429:
                return rec
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            rec["status"] = "error"
        time.sleep(120 * (attempt + 1))
    return rec


def flickr_records(work: Path, ids: list[str]) -> dict[str, dict]:
    cache = work / "flickr_oembed.jsonl"
    recs = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            recs[r["flickr_id"]] = r
    with cache.open("a") as f:
        for cid in ids:
            if cid in recs:
                continue
            rec = oembed(cid)
            if (
                isinstance(rec["status"], int)
                and rec["status"] < 500
                and rec["status"] != 429
            ):
                recs[cid] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
            time.sleep(2.5)
    return recs


def pick(captions: list[str], seed: str) -> str | None:
    good = [c.strip() for c in captions if len(c.split()) >= 4]
    good = good or [c.strip() for c in captions if c.strip()]
    return random.Random(seed).choice(good) if good else None


def select_clips(work: Path) -> list[dict]:
    caps = {
        s: json.loads((work / "avcaps" / f"{s}_captions.json").read_text())
        for s in SPLITS
    }
    clips = [(cid, s) for s in SPLITS for cid in caps[s]]
    dur = durations(work, clips)
    lic = flickr_records(work, [cid for cid, _ in clips])
    rows = []
    for cid, split in clips:
        c, rec = caps[split][cid], lic.get(cid, {})
        audio_caption = pick(c.get("audio_captions", []), f"a{cid}")
        visual_caption = pick(c.get("visual_captions", []), f"v{cid}")
        if dur[cid] < WINDOW or not audio_caption or not visual_caption:
            continue
        if not OPEN_LICENCE.search(rec.get("license_url") or ""):
            continue
        owner, owner_url = rec.get("author_name") or "", rec.get("author_url") or ""
        # credit the profile id instead of a display name that is an e-mail address
        if EMAIL.search(owner):
            owner = owner_url.rstrip("/").rsplit("/", 1)[-1]
        rows.append(
            {
                "id": cid,
                "visual_caption": visual_caption,
                "audio_caption": audio_caption,
                "n_visual_captions": len(c.get("visual_captions", [])),
                "n_audio_captions": len(c.get("audio_captions", [])),
                "avcaps_split": split,
                "source_duration_s": round(dur[cid], 3),
                "flickr_title": rec.get("title") or "",
                "flickr_owner": owner,
                "flickr_owner_url": owner_url,
                "flickr_url": rec.get("web_page") or "",
                "licence": rec.get("license") or "",
                "licence_url": rec["license_url"],
            }
        )
    return sorted(rows, key=lambda r: r["id"])


def encode(row: dict, work: Path) -> None:
    src = work / "videos" / f"{row['avcaps_split']}_videos" / f"{row['id']}.mp4"
    video = work / "encoded" / f"{row['id']}.mp4"
    audio = work / "encoded" / f"{row['id']}.flac"
    if not (video.exists() and audio.exists()):
        with tempfile.TemporaryDirectory() as td:
            v, a = Path(td) / "v.mp4", Path(td) / "a.flac"
            ffmpeg("-t", WINDOW, "-i", src, *VIDEO_OPTS, v)
            ffmpeg("-t", WINDOW, "-i", src, *AUDIO_OPTS, a)
            # ffmpeg leaves some soundtracks a few ms short or long
            wav, sr = sf.read(a, dtype="int16")
            n = int(WINDOW * sr)
            wav = np.pad(wav, (0, max(0, n - len(wav))))[:n]
            sf.write(a, wav, sr, format="FLAC", subtype="PCM_16")
            v.replace(video)
            a.replace(audio)
    out = work / "media" / f"{row['id']}.mp4"
    if not out.exists():
        tmp = out.with_suffix(".tmp.mp4")
        ffmpeg("-i", video, *STRIP_OPTS, tmp)
        tmp.replace(out)


def drop_bad(rows: list[dict], work: Path) -> list[dict]:
    kept, seen = [], {}
    for r in rows:
        video = (work / "media" / f"{r['id']}.mp4").read_bytes()
        audio = (work / "encoded" / f"{r['id']}.flac").read_bytes()
        wav, _ = sf.read(work / "encoded" / f"{r['id']}.flac", dtype="int16")
        if not wav.any():
            print("drop: silent soundtrack", r["id"])
            continue
        key = hashlib.md5(video).hexdigest() + hashlib.md5(audio).hexdigest()
        if key in seen:
            print("drop: duplicate of", seen[key], r["id"])
            continue
        seen[key] = r["id"]
        kept.append(r)
    return kept


def write_split(
    out: Path, name: str, data: dict, features: Features, shard_rows: int = 10**6
) -> None:
    (out / name).mkdir(parents=True, exist_ok=True)
    n_rows = len(next(iter(data.values())))
    n = (n_rows + shard_rows - 1) // shard_rows
    for k in range(n):
        part = {c: v[k * shard_rows : (k + 1) * shard_rows] for c, v in data.items()}
        Dataset.from_dict(part, features=features).to_parquet(
            out / name / f"test-{k:05d}-of-{n:05d}.parquet"
        )


def media_bytes(path: Path) -> dict:
    return {"bytes": path.read_bytes(), "path": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    work, out = args.work_dir, args.out_dir

    fetch_avcaps(work)
    rows = select_clips(work)
    print("clips after duration and licence filter:", len(rows))
    (work / "encoded").mkdir(parents=True, exist_ok=True)
    (work / "media").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda r: encode(r, work), rows))
    rows = drop_bad(rows, work)
    print("clips:", len(rows))

    ids = [r["id"] for r in rows]
    query_ids = [f"q{i}" for i in ids]
    write_split(
        out,
        "queries",
        {
            "id": query_ids,
            "audio": [media_bytes(work / "encoded" / f"{i}.flac") for i in ids],
            "text": [r["visual_caption"] for r in rows],
        },
        Features(
            {
                "id": Value("string"),
                "audio": Audio(sampling_rate=SR),
                "text": Value("string"),
            }
        ),
        shard_rows=200,
    )
    write_split(
        out,
        "corpus",
        {"id": ids, "video": [media_bytes(work / "media" / f"{i}.mp4") for i in ids]},
        Features({"id": Value("string"), "video": Video()}),
        shard_rows=200,
    )
    write_split(
        out,
        "qrels",
        {"query-id": query_ids, "corpus-id": ids, "score": [1] * len(ids)},
        Features(
            {
                "query-id": Value("string"),
                "corpus-id": Value("string"),
                "score": Value("int64"),
            }
        ),
    )
    meta = {k: [r[k] for r in rows] for k in rows[0]}
    meta["query_id"] = query_ids
    write_split(out, "metadata", meta, Dataset.from_dict(meta).features)


if __name__ == "__main__":
    main()
