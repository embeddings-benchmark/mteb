"""Build YLIMEDAVClassification from YLI-MED (a YFCC100M subset).

Input: a Flickr video (H.264, 360 px high, no audio stream) with its original soundtrack (FLAC mono 44.1 kHz).
Label: one of the ten YLI-MED events, from the annotator-verified positives of YLI-MED v1.4.

1. Read the video rows of the YFCC100M metadata and the YLI-MED v1.4 annotations (Multimedia Commons copies).
2. Keep positives without added music or animation whose licence is not NoDerivs. Uploaders in both official
   sets lose their training videos.
3. Look up every video on Flickr and keep those that are still public under CC BY, BY-SA, BY-NC, BY-NC-SA, CC0 or PDM.
4. Download and re-encode the videos (cut at 120 s). Drop exact re-uploads (same soundtrack), keeping the earlier one.
5. Read on-screen text with OCR and drop clips whose text names their own event.
6. Split by uploader: start from the official Training/Test sets and move whole single-event uploaders until every
   event has 30-40 test clips.
7. Write train/test (id, video, audio, label) and an attribution config, with container metadata stripped.

Every step caches its output in the work dir. The YFCC100M metadata is a 65 GB download.
Needs ffmpeg, ffprobe and curl on the PATH, pandas, datasets and rapidocr_onnxruntime.

    python scripts/data/yli_med_av_classification/create_data.py work YLIMEDAVClassification
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
MMC = "https://multimedia-commons.s3-us-west-2.amazonaws.com"
ANNOTATIONS = f"{MMC}/subsets/YLI-MED/annotations/YLI-MED_Corpus_v.1.4.txt"
TEST_MIN, TEST_MAX = 30, 40

# words on screen that name the event
EVENT_WORDS = {
    "Birthday_Party": r"birthday|b-day|bday|cumplea|geburtstag|anniv",
    "Flash_Mob": r"flash ?mob|flashmob",
    "Getting_a_Vehicle_Unstuck": r"stuck|mud|unstuck|tow",
    "Parade": r"parade|carnival|mardi|festival|march",
    "Person_Attempting_a_Board_Trick": r"skate|board|ollie|kickflip|snowboard",
    "Person_Grooming_an_Animal": r"groom|furminator|brush|bath",
    "Person_Hand-Feeding_an_Animal": r"feed|feeding",
    "Person_Landing_a_Fish": r"fish|bass|trout|salmon|catch",
    "Wedding_Ceremony": r"wedding|bride|groom|married|marriage|vows",
    "Working_on_a_Woodworking_Project": r"wood|lathe|carv|saw|router",
}
# Flickr licence ids, as embedded in a video's page
FLICKR_LICENCES = {
    0: "all-rights-reserved",
    1: "cc-by-nc-sa-2.0",
    2: "cc-by-nc-2.0",
    3: "cc-by-nc-nd-2.0",
    4: "cc-by-2.0",
    5: "cc-by-sa-2.0",
    6: "cc-by-nd-2.0",
    7: "no-known-copyright",
    8: "us-gov",
    9: "cc0-1.0",
    10: "pdm",
    11: "cc-by-4.0",
    12: "cc-by-sa-4.0",
    13: "cc-by-nd-4.0",
    14: "cc-by-nc-4.0",
    15: "cc-by-nc-sa-4.0",
    16: "cc-by-nc-nd-4.0",
}
OPEN_LICENCES = {
    "cc0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "pdm": "https://creativecommons.org/publicdomain/mark/1.0/",
}
for _k in ("by", "by-sa", "by-nc", "by-nc-sa"):
    for _v in ("2.0", "4.0"):
        OPEN_LICENCES[f"cc-{_k}-{_v}"] = (
            f"https://creativecommons.org/licenses/{_k}/{_v}/"
        )


def curl(url: str, out: Path) -> None:
    if not out.exists() or out.stat().st_size == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-sfLA", UA, "-C", "-", "--retry", "20", "-o", out, url],
            check=True,
        )


def yfcc_videos(raw: Path, out: Path) -> pd.DataFrame:
    """The video rows (marker = 1) of YFCC100M with their Multimedia Commons key."""
    if not out.exists():
        db = raw / "yfcc100m_dataset.sqlite"
        curl(f"{MMC}/tools/etc/yfcc100m_dataset.sql", db)
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        cols = "photoid, uid, unickname, pageurl, downloadurl, licensename, licenseurl"
        query = f"SELECT {cols} FROM yfcc100m_dataset WHERE photoid >= ? AND photoid < ? AND marker = 1"
        lo, hi = con.execute(
            "SELECT min(photoid), max(photoid) FROM yfcc100m_dataset"
        ).fetchone()
        step = 200_000_000
        parts = [
            pd.read_sql(query, con, params=(a, a + step))
            for a in range(lo - lo % step, hi + 1, step)
        ]
        df = pd.concat(parts, ignore_index=True)
        # the Multimedia Commons key is md5(downloadurl) with each byte printed as %x, without zero padding
        df["hash"] = [
            "".join("%x" % b for b in hashlib.md5(u.encode()).digest())
            for u in df.downloadurl
        ]
        df.to_parquet(out)
    return pd.read_parquet(out)


def select(videos: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    d = annotations[annotations.RELATION_TO_EVENT == "Positive"]
    d = d.merge(videos, left_on="VIDEO_IDENTIFIER", right_on="hash")
    d = d[
        d.MUSICAL_SCORE.str.upper().eq("N")
        & d.ANIMATION.str.upper().eq("N")
        & ~d.licensename.str.contains("NoDerivs")
    ]
    in_both = d.groupby("uid").SET.nunique().loc[lambda s: s > 1].index
    d = d[~(d.uid.isin(in_both) & (d.SET == "Training"))]
    return d.assign(id=d.hash).reset_index(drop=True)


def flickr_status(photoid: int, uid: str, cache: Path) -> dict:
    """HTTP status and current licence of a video's Flickr page (the licence id sits next to "mediaType":"video")."""
    f = cache / f"{photoid}.json"
    if not f.exists():
        url = f"https://www.flickr.com/photos/{uid}/{photoid}/"
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                resp = urllib.request.urlopen(req, timeout=60)
                code, page = resp.status, resp.read().decode("utf-8", "ignore")
            except urllib.error.HTTPError as e:
                code, page = e.code, ""
            except Exception:
                time.sleep(30 * (attempt + 1))
                continue
            if code == 429 or code >= 500:
                time.sleep(300)
                continue
            break
        else:
            raise RuntimeError(f"no answer from {url}")
        patterns = (
            r'"mediaType":"video","contentType":\d+,"license":(\d+)',
            r'"mediaType":"video","license":(\d+)',
            r'"license":(\d+)[^{}]{0,200}"mediaType":"video"',
        )
        m = next((m for pat in patterns if (m := re.search(pat, page))), None)
        licence = (
            int(m.group(1)) if m and code == 200 and str(photoid) in page else None
        )
        status = {
            "http": code,
            "license_id": licence,
            "checked": datetime.date.today().isoformat(),
        }
        f.write_text(json.dumps(status))
        time.sleep(2.5)
    return json.loads(f.read_text())


def transcode(src: Path, video: Path, audio: Path) -> None:
    """Video: H.264 yuv420p CRF 23, 360 px high, at most 30 fps, no audio. Audio: FLAC mono 44.1 kHz 16-bit."""
    head = ["ffmpeg", "-v", "error", "-y", "-i", src, "-t", "120"]
    if not video.exists():
        opts = "-an -map 0:v:0 -vf scale=-2:360,fps=fps='min(source_fps,30)' -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart -map_metadata -1"
        tmp = video.with_suffix(".tmp.mp4")
        subprocess.run([*head, *opts.split(), tmp], check=True, timeout=1200)
        tmp.replace(video)
    if not audio.exists():
        opts = (
            "-vn -map 0:a:0 -ac 1 -ar 44100 -c:a flac -sample_fmt s16 -map_metadata -1"
        )
        tmp = audio.with_suffix(".tmp.flac")
        subprocess.run([*head, *opts.split(), tmp], check=True, timeout=600)
        tmp.replace(audio)


def fetch_media(h: str, work: Path) -> bool:
    video, audio = work / "media" / f"{h}.mp4", work / "media" / f"{h}.flac"
    if video.exists() and audio.exists():
        return True
    src = work / "mp4" / f"{h}.mp4"
    if not src.exists():
        url = f"{MMC}/data/videos/mp4/{h[:3]}/{h[3:6]}/{h}.mp4"
        part = src.with_suffix(".part")
        cmd = ["curl", "-sfA", UA, "--retry", "5", "-m", "600", "-o", part, url]
        if subprocess.run(cmd).returncode != 0:
            return False
        part.replace(src)
    try:
        transcode(src, video, audio)
    except Exception as e:  # no audio stream or a broken file
        print("skip", h, str(e)[:100])
        return False
    return True


_ocr = None


def ocr_frames(args: tuple[str, Path, Path]) -> None:
    """OCR lines (confidence >= 0.5) of frames at 1 fps over the first and last 5 s and at 25, 50 and 75 %."""
    global _ocr
    h, path, cache = args
    out = cache / f"{h}.json"
    if out.exists():
        return
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    cmd = ["ffprobe", *"-v error -show_entries format=duration -of csv=p=0".split()]
    dur = float(subprocess.run([*cmd, path], capture_output=True, text=True).stdout)
    ts = (
        [x + 0.1 for x in range(5)]
        + [dur * q for q in (0.25, 0.5, 0.75)]
        + [dur - 0.15 - x for x in range(5)]
    )
    ts = sorted({round(min(max(x, 0.0), max(dur - 0.15, 0.0)), 2) for x in ts})
    res = []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(ts):
            png = f"{td}/{i}.png"
            cmd = ["ffmpeg", "-v", "error", "-ss", str(t), "-i", path]
            subprocess.run([*cmd, "-frames:v", "1", "-y", png])
            if Path(png).exists():
                lines = _ocr(png)[0] or []
                res.append({"t": t, "text": [x[1] for x in lines if x[2] >= 0.5]})
    out.write_text(json.dumps(res))


def names_event_on_screen(event: str, ocr_file: Path) -> bool:
    frames = json.loads(ocr_file.read_text())
    screen = " ".join(x for frame in frames for x in frame["text"]).lower()
    return re.search(EVENT_WORDS[event], screen) is not None


def split_by_uploader(d: pd.DataFrame) -> pd.Series:
    split = d.SET.map({"Training": "train", "Test": "test"})
    multi = d.groupby("uid").label.nunique().loc[lambda s: s > 1].index
    rng = np.random.default_rng(0)
    for label in sorted(d.label.unique()):
        c = d.label == label
        users = (
            d[c & ~d.uid.isin(multi)]
            .assign(split=split)
            .groupby("uid")
            .agg(n=("id", "size"), split=("split", "first"))
        )
        users = users.iloc[rng.permutation(len(users))].sort_values("n", kind="stable")
        n_test = (split[c] == "test").sum()
        if n_test > TEST_MAX:
            for uid, u in users[users.split == "test"].iterrows():
                if n_test <= TEST_MAX:
                    break
                if n_test - u.n >= TEST_MIN:
                    split[d.uid == uid] = "train"
                    n_test -= u.n
        elif n_test < TEST_MIN:
            for uid, u in users[users.split == "train"].iterrows():
                if n_test >= TEST_MIN:
                    break
                if n_test + u.n <= TEST_MAX:
                    split[d.uid == uid] = "test"
                    n_test += u.n
        assert TEST_MIN <= n_test <= TEST_MAX, (label, n_test)
    return split


def stripped(path: str) -> dict:
    """The file's streams, copied without container metadata."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / Path(path).name
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0", "-c", "copy"]
        opts = "-map_metadata -1 -fflags +bitexact -movflags +faststart".split()
        subprocess.run([*cmd, *opts, out], check=True)
        return {"bytes": out.read_bytes(), "path": None}


def write_dataset(d: pd.DataFrame, events: list[str], out: Path) -> None:
    from datasets import Audio, ClassLabel, Dataset, Features, Value, Video

    features = Features(
        {
            "id": Value("string"),
            "video": Video(),
            "audio": Audio(),
            "label": ClassLabel(names=events),
        }
    )
    # e-mail-like screen names become the account id
    owner = [
        uid if re.search(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", n, re.I) else n
        for uid, n in zip(d.uid, d.unickname.map(urllib.parse.unquote_plus))
    ]
    attribution = pd.DataFrame(
        {
            "id": d.id,
            "flickr_photo_id": d.photoid.astype(str),
            "owner_id": d.uid,
            "owner_name": owner,
            "page_url": d.pageurl.str.replace("http://", "https://"),
            "license": d.license,
            "license_url": d.license_url,
            "license_checked": d.checked,
        }
    )
    for split in ("train", "test"):
        part = d[d.split == split]
        n = -(-len(part) // 100)
        (out / "data").mkdir(parents=True, exist_ok=True)
        for k in range(n):
            x = part.iloc[k * 100 : (k + 1) * 100]
            rows = {
                "id": x.id.tolist(),
                "video": x.video.map(stripped).tolist(),
                "audio": x.audio.map(stripped).tolist(),
                "label": x.label.tolist(),
            }
            Dataset.from_dict(rows, features=features).to_parquet(
                out / "data" / f"{split}-{k:05d}-of-{n:05d}.parquet"
            )
        (out / "attribution").mkdir(parents=True, exist_ok=True)
        Dataset.from_pandas(
            attribution.loc[part.index], preserve_index=False
        ).to_parquet(out / "attribution" / f"{split}-00000-of-00001.parquet")


def main(work: Path, out: Path) -> None:
    raw = work / "raw"
    curl(ANNOTATIONS, raw / "YLI-MED_Corpus_v.1.4.txt")
    annotations = pd.read_csv(raw / "YLI-MED_Corpus_v.1.4.txt", sep="\t")
    d = select(yfcc_videos(raw, work / "yfcc_videos.parquet"), annotations)
    print("positives, original audio, not NoDerivs", len(d))

    (work / "flickr").mkdir(exist_ok=True)
    status = pd.DataFrame(
        [flickr_status(r.photoid, r.uid, work / "flickr") for r in d.itertuples()],
        index=d.index,
    )
    d = d.join(status)
    d["license"] = d.license_id.map(FLICKR_LICENCES)
    d = d[(d.http == 200) & d.license.isin(OPEN_LICENCES)].copy()
    d["license_url"] = d.license.map(OPEN_LICENCES)
    print("public with an open licence today", len(d))

    (work / "mp4").mkdir(exist_ok=True)
    (work / "media").mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda h: fetch_media(h, work), d.id))
    d = d[ok].assign(
        video=[str(work / "media" / f"{h}.mp4") for h in d.id[ok]],
        audio=[str(work / "media" / f"{h}.flac") for h in d.id[ok]],
    )
    d["audio_md5"] = [hashlib.md5(Path(a).read_bytes()).hexdigest() for a in d.audio]
    d = d.sort_values("photoid").drop_duplicates("audio_md5")
    print("media, no re-uploads", len(d))

    ocr_cache = work / "ocr"
    ocr_cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        jobs = [(h, v, ocr_cache) for h, v in zip(d.id, d.video)]
        list(ex.map(ocr_frames, jobs, chunksize=4))
    on_screen = [
        names_event_on_screen(e, ocr_cache / f"{h}.json")
        for e, h in zip(d.EVENT_CATEGORY, d.id)
    ]
    d = d[~np.array(on_screen)]
    print("event not named on screen", len(d))

    events = sorted(
        annotations[annotations.RELATION_TO_EVENT == "Positive"].EVENT_CATEGORY.unique()
    )
    d["label"] = d.EVENT_CATEGORY.map(events.index)
    d["split"] = split_by_uploader(d)
    assert d.groupby("uid").split.nunique().max() == 1
    print(d.groupby(["EVENT_CATEGORY", "split"]).size().unstack())

    write_dataset(d.sort_values("id"), events, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
