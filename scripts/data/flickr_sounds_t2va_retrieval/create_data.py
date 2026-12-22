"""Build FlickrSoundsT2VARetrieval from YFCC100M.

Query: the title and description a Flickr user wrote for their own video, which mentions a sound.
Target: that video (H.264, 360 px high, no audio stream) with its original soundtrack (FLAC mono 44.1 kHz).

1. Read the video rows of the YFCC100M metadata (Multimedia Commons copy).
2. Keep 5-90 s videos that are not NoDerivs and not in DiDeMo, NExT-QA (VidOR), AVCaps or YLI-MED, whose English
   text of 8-60 words names a specific sound and does not point to added or missing audio. One video per uploader.
3. Download and re-encode the videos. Drop near-silent, black and still clips and texts whose only sound words are
   as often visual as audible.
4. Look up every item on Flickr and keep those that are still public under CC BY, BY-SA, BY-NC, BY-NC-SA, CC0 or PDM.
5. Read on-screen text with OCR. Drop items that show two or more query words, and the items marked drop in
   review_decisions.tsv: one query word in a title card or caption, or not a natural recording. These decisions were
   made by Claude Opus 5.5 (Anthropic), a vision-language model, from frames, the text and AudioSet tags; they were
   not checked by a person.
6. Write corpus, queries, qrels and an attribution config.

Every step caches its output in the work dir. The YFCC100M metadata is a 65 GB download.
Needs ffmpeg and curl on the PATH, pandas, datasets, torchcodec and rapidocr_onnxruntime.

    python scripts/data/flickr_sounds_t2va_retrieval/create_data.py work FlickrSoundsT2VARetrieval
"""

from __future__ import annotations

import datetime
import hashlib
import html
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
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
MMC = "https://multimedia-commons.s3-us-west-2.amazonaws.com"
SOURCES = {
    "video_length.txt": f"{MMC}/data/videos/metadata/video_length.txt",
    "YLI-MED_Corpus_v.1.4.txt": f"{MMC}/subsets/YLI-MED/annotations/YLI-MED_Corpus_v.1.4.txt",
    "nextqa_map_vid_vidorID.json": "https://raw.githubusercontent.com/doc-doc/NExT-QA/main/dataset/nextqa/map_vid_vidorID.json",
}
for _s in ("train", "val", "test"):
    SOURCES[f"didemo_{_s}.json"] = (
        f"https://raw.githubusercontent.com/LisaAnne/LocalizingMoments/master/data/{_s}_data.json"
    )
    SOURCES[f"avcaps_{_s}.json"] = (
        f"https://huggingface.co/datasets/TUT-ARG/AVCaps/resolve/main/{_s}_captions.json"
    )

SOUND = re.compile(
    r"\bsing(s|ing)\b|\bsang\b|\bchoir\b|\bchant(s|ing)\b|\bscream(s|ing|ed)?\b|\bshriek(s|ing)?\b|\bcheer(s|ing|ed)\b|"
    r"\blaugh(s|ing|ed|ter)?\b|\bgiggl(e|es|ing)\b|\bcry(ing)?\b|\bcries\b|\bsob(s|bing)\b|\bwhistl(e|es|ing)\b|\bclap(s|ping)\b|"
    r"\bapplause\b|\bhumming\b|\byodel(ing|ling)?\b|"
    r"\bbark(s|ing|ed)?\b|\bmeow(s|ing|ed)?\b|\bmiaow\w*\b|\bpurr(s|ing|ed)?\b|\bchirp(s|ing|ed)?\b|\btweeting\b|\bcrow(s|ing|ed)\b|"
    r"\bquack(s|ing)?\b|\bmoo(s|ing)\b|\broar(s|ing|ed)?\b|\bhowl(s|ing|ed)?\b|\bhiss(es|ing|ed)?\b|\bbuzz(es|ing)\b|\bcroak(s|ing)?\b|"
    r"\bbirdsong\b|\bgrowl(s|ing)?\b|\bsnor(e|es|ing)\b|\bbleat(s|ing)?\b|\bneigh(s|ing)?\b|\bhonk(s|ing|ed)?\b|\bcoo(s|ing)\b|"
    r"\bsquawk(s|ing)?\b|\bsqueak(s|ing|y)?\b|\bsqueal(s|ing)?\b|"
    r"\bguitar(s|ist)?\b|\bpiano\b|\bdrum(s|ming|mer|mers)?\b|\bviolin(ist)?\b|\bfiddl(e|er|ing)\b|\bbagpipe(s|r)?\b|\btrumpet(s|er)?\b|"
    r"\bsaxophone\b|\bsax\b|\borchestra\b|\baccordion\b|\bbanjo\b|\bukulele\b|\bharmonica\b|\bflute\b|\bcello\b|\borgan\b|\bbells?\b|"
    r"\bchimes?\b|\bgong\b|\bdidgeridoo\b|\bsteel ?(pan|drum)s?\b|\bbrass band\b|\bmarching band\b|\bharp\b|\bxylophone\b|\bmarimba\b|"
    r"\btuba\b|\btrombone\b|\bclarinet\b|\btabla\b|\bsitar\b|\bbugle\b|\bkazoo\b|\btambourine\b|\bcarillon\b|\bbeatbox\w*\b|"
    r"\bengine(s)?\b|\brev(s|ving|ved)\b|\bhorn(s)?\b|\bsiren(s)?\b|\bbeep(s|ing)\b|\balarm\b|\brumbl(e|es|ing)\b|\bbang(s|ing|ed)\b|"
    r"\bboom(s|ing)?\b|\bexplosion(s)?\b|\bexplod(e|es|ing)\b|\bclatter(ing)?\b|\bticking\b|\bthunder(storm)?\b|\bcrackl(e|es|ing)\b|"
    r"\bsplash(es|ing)?\b|\bfireworks?\b|\bgunshot(s)?\b|\bchainsaw\b|\bjackhammer\b|\bhammering\b|\bsawing\b|\bdrilling\b|\bwhirr?(ing)?\b|"
    r"\bwind chimes?\b|\bwaterfall\b|\bwaves crash\w*\b|\bpouring rain\b|\bheavy rain\b|\bhail(storm)?\b|\bstorm\b|"
    r"sound(s)? of\b|\b(hear|heard|hearing|listen to|listen for|listening to) (the|a|an|him|her|them|his|her|my|our|some|how|it|that|this)\b|"
    r"\bplay(s|ing|ed)? (the |a |his |her |some |on (a |the )?)?(guitar|piano|drums?|violin|fiddle|bagpipes?|trumpet|sax|saxophone|flute|"
    r"accordion|banjo|harp|cello|organ|bells?|ukulele|harmonica|didgeridoo|tuba|trombone|clarinet|xylophone)\b",
    re.I,
)
# sound words that are as often seen as heard
WEAK = set(
    "storm storms thunderstorm hail hailstorm fireworks firework waterfall engine engines splash splashes splashing "
    "boom booms booming crows bell horn horns alarm".split()
)
ADDED_AUDIO = re.compile(
    r"\bno (sound|audio)\b|\bwithout (sound|audio)\b|\b(sound|audio) (is )?(off|muted)\b|\bmuted?\b|\bsorry (about|for) the (sound|audio|noise)\b|"
    r"\bmusic:|\bsong:|♪|\btrack:|\bsoundtrack\b|\bmusic (by|from|:)|\bsong (by|from|:|title)|\bremix\b|\blyrics\b|\bset to (the )?music\b|"
    r"\bbackground music\b|\bmusic video\b|\bmusic is\b|\bthe music\b.*\bby\b|\bcopyright\b|©|\bmixtape\b|\bdj\b|\bslideshow\b|\bslide show\b|"
    r"\btime-?lapse\b|\bstop motion\b|\banimation\b",
    re.I,
)
NOT_NATURAL = re.compile(
    r"\btime[- ]?lapse\b|\bvideo ?games?\b|\bgameplay\b|\bminecraft\b|\bxbox\b|\bplaystation\b|\bnintendo\b|\bwii\b|\bsecond life\b|\bmachinima\b|"
    r"\bvirtual world\b|\b(?:sound|audio) only\b|\bonly (?:sound|audio)\b|\bscreen ?(?:capture|cast|recording)\b|\bmidi\b|"
    r"\bmusic\b[^.]{0,40}\b(?:provided by|courtesy of)\b",
    re.I,
)
CAMERA_TITLE = re.compile(
    r"^(mvi|dsc[nf]?|img|vid|mov|pict|p\d{3,}|dscf|cimg|sany|hpim|imgp|mah|gopr|clip|video|movie|film|untitled)[\s_\-]*\d*[\s_\-]*\d*$|"
    r"^[\d\s_\-\.:/]+$|^(movie|video|clip)\s*\d+$",
    re.I,
)
FUNCTION_WORDS = set(
    "the a an and of to in on at is are was were with for this that it my our his her their from by as we i you he she they be been "
    "have has had not but or so very just".split()
)
OCR_STOP = set(
    "about after again before being could every first great little other right their there these thing think those three today under "
    "where which while would video sound sounds music singing playing listen people really".split()
)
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


def clean(s: str | None) -> str:
    s = urllib.parse.unquote_plus(s or "")
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_english(s: str) -> bool:
    w = re.findall(r"[a-z']+", s.lower())
    return (
        len(w) > 0
        and sum(x in FUNCTION_WORDS for x in w) / len(w) >= 0.25
        and sum(c.isascii() for c in s) / len(s) > 0.97
    )


def yfcc_videos(raw: Path, out: Path) -> pd.DataFrame:
    """The video rows (marker = 1) of YFCC100M with their Multimedia Commons key and duration."""
    if not out.exists():
        db = raw / "yfcc100m_dataset.sqlite"
        curl(f"{MMC}/tools/etc/yfcc100m_dataset.sql", db)
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        cols = "photoid, uid, unickname, title, description, pageurl, downloadurl, licensename, licenseurl"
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
        length = {}
        for line in open(raw / "video_length.txt"):
            q = line.split()
            if len(q) == 2:
                hh, mm, ss = q[1].split(":")
                length[q[0][:-4]] = int(hh) * 3600 + int(mm) * 60 + float(ss)
        df["duration"] = df.hash.map(length)
        df.to_parquet(out)
    return pd.read_parquet(out)


def mine(df: pd.DataFrame, raw: Path) -> pd.DataFrame:
    df = df[df.duration.between(5, 90) & ~df.licensename.str.contains("NoDerivs")]
    excluded: set[str] = set()
    for s in ("train", "val", "test"):
        excluded |= {
            str(x["video"]).split("_")[1]
            for x in json.load(open(raw / f"didemo_{s}.json"))
        }
        excluded |= set(json.load(open(raw / f"avcaps_{s}.json")))
    excluded |= set(json.load(open(raw / "nextqa_map_vid_vidorID.json")))
    ylimed = set(
        pd.read_csv(raw / "YLI-MED_Corpus_v.1.4.txt", sep="\t").VIDEO_IDENTIFIER
    )
    df = df[~df.photoid.astype(str).isin(excluded) & ~df.hash.isin(ylimed)]

    title = df.title.map(clean)
    title = title.where(~title.str.match(CAMERA_TITLE), "")
    text = (
        (title + ". " + df.description.map(clean))
        .str.strip(". ")
        .str.replace(r"\.\s*\.", ".", regex=True)
    )
    df = df.assign(text=text)
    df = df[df.text.str.split().str.len().between(8, 60)]
    df = df[df.text.map(is_english)]
    df = df[df.text.str.contains(SOUND) & ~df.text.str.contains(ADDED_AUDIO)]
    df["sound_terms"] = df.text.map(
        lambda s: sorted({m.group(0).lower() for m in SOUND.finditer(s)})
    )
    return (
        df.sample(frac=1, random_state=0).drop_duplicates("uid").drop_duplicates("text")
    )


def download(h: str, mp4_dir: Path) -> None:
    out = mp4_dir / f"{h}.mp4"
    if not out.exists():
        url = f"{MMC}/data/videos/mp4/{h[:3]}/{h[3:6]}/{h}.mp4"
        part = out.with_suffix(".part")
        cmd = ["curl", "-sfA", UA, "--retry", "5", "-m", "600", "-o", part, url]
        if subprocess.run(cmd).returncode == 0:
            part.replace(out)


def loudness(src: Path) -> tuple[float | None, float | None]:
    cmd = ["ffmpeg", "-nostats", "-i", src, *"-vn -af volumedetect -f null -".split()]
    log = subprocess.run(cmd, capture_output=True, text=True, timeout=300).stderr
    mean = re.search(r"mean_volume: (-?[\d.]+) dB", log)
    peak = re.search(r"max_volume: (-?[\d.]+) dB", log)
    mean = float(mean.group(1)) if mean else None
    peak = float(peak.group(1)) if peak else None
    return mean, peak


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


def encode(
    h: str, mp4_dir: Path, media: Path
) -> tuple[float | None, float | None] | None:
    src = mp4_dir / f"{h}.mp4"
    try:
        transcode(src, media / f"{h}.mp4", media / f"{h}.flac")
        return loudness(src)
    except Exception as e:  # no audio stream or a broken file
        print("skip", h, str(e)[:100])
        return None


def picture_stats(path: str) -> tuple[float, float, float]:
    """Mean luma, mean frame-to-frame change and share of pixels above 40, over 12 evenly spaced frames."""
    from torchcodec.decoders import VideoDecoder

    v = VideoDecoder(path, dimension_order="NHWC")
    n = v.metadata.num_frames or 1
    idx = sorted({min(n - 1, int((k + 0.5) / 12 * n)) for k in range(12)})
    f = v.get_frames_at(idx).data.float().numpy()
    y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    motion = float(np.abs(np.diff(y, axis=0)).mean()) if len(y) > 1 else 0.0
    return float(y.mean()), motion, float((y > 40).mean())


def media_checks(d: pd.DataFrame, work: Path) -> pd.DataFrame:
    """Download and encode the candidates, then drop silent, black and still clips and weak sound words."""
    mp4_dir, media = work / "mp4", work / "media"
    mp4_dir.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda h: download(h, mp4_dir), d.hash))
    d = d[[(mp4_dir / f"{h}.mp4").exists() for h in d.hash]]
    with ThreadPoolExecutor(8) as ex:
        loud = list(ex.map(lambda h: encode(h, mp4_dir, media), d.hash))
    d = d.assign(
        mean_db=[x[0] if x else None for x in loud],
        max_db=[x[1] if x else None for x in loud],
        video=[str(media / f"{h}.mp4") for h in d.hash],
        audio=[str(media / f"{h}.flac") for h in d.hash],
    )
    d = d[[Path(v).exists() and Path(a).exists() for v, a in zip(d.video, d.audio)]]
    d = d[(d.mean_db >= -50) & (d.max_db >= -40)]
    d = d[d.sound_terms.map(lambda ts: any(t.lower() not in WEAK for t in ts))]
    d = d[~d.text.str.contains(NOT_NATURAL)]
    with ProcessPoolExecutor(6) as ex:
        stats = list(ex.map(picture_stats, d.video, chunksize=8))
    luma, motion, lit = (np.array([s[k] for s in stats]) for k in range(3))
    d = d[~((luma < 3) & (lit < 0.02)) & (motion >= 0.5)]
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


_ocr = None


def ocr_frames(args: tuple[str, str, Path]) -> None:
    """OCR lines (confidence >= 0.5) of frames at 1 fps over the first and last 5 s and at 25, 50 and 75 %."""
    global _ocr
    h, path, cache = args
    out = cache / f"{h}.json"
    if out.exists():
        return
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    cmd = [
        "ffprobe",
        *"-v error -show_entries format=duration -of csv=p=0".split(),
        path,
    ]
    dur = float(subprocess.run(cmd, capture_output=True, text=True).stdout.strip())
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
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str(t),
                    "-i",
                    path,
                    "-frames:v",
                    "1",
                    "-y",
                    png,
                ]
            )
            if Path(png).exists():
                lines = _ocr(png)[0] or []
                res.append({"t": t, "text": [x[1] for x in lines if x[2] >= 0.5]})
    out.write_text(json.dumps(res))


def query_words_on_screen(text: str, ocr_file: Path) -> int:
    """Number of query words (>= 5 letters, not in OCR_STOP) found in the frames' OCR text."""
    screen = " ".join(
        x for frame in json.loads(ocr_file.read_text()) for x in frame["text"]
    )
    screen = re.sub(r"[^a-z0-9]", "", screen.lower())
    words = {
        w
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) >= 5 and w not in OCR_STOP
    }
    # a plural on one side only still matches
    return sum(
        (w[:-1] if w.endswith("s") and len(w) >= 6 else w) in screen for w in words
    )


def write_dataset(d: pd.DataFrame, out: Path) -> None:
    from datasets import Audio, Dataset, Features, Value, Video

    def shards(
        name: str,
        rows: Callable[[pd.DataFrame], dict],
        features: Features,
        size: int = 100,
    ) -> None:
        (out / name).mkdir(parents=True, exist_ok=True)
        n = max(1, -(-len(d) // size))
        for k in range(n):
            part = d.iloc[k * size : (k + 1) * size]
            Dataset.from_dict(rows(part), features=features).to_parquet(
                out / name / f"test-{k:05d}-of-{n:05d}.parquet"
            )

    def read(path: str) -> dict:
        return {"bytes": Path(path).read_bytes(), "path": None}

    def strings(*cols: str) -> Features:
        return Features({c: Value("string") for c in cols})

    corpus_ids, query_ids = "v_" + d.id, "q_" + d.id
    shards(
        "corpus",
        lambda x: {
            "id": corpus_ids[x.index].tolist(),
            "video": x.video.map(read).tolist(),
            "audio": x.audio.map(read).tolist(),
        },
        Features({"id": Value("string"), "video": Video(), "audio": Audio()}),
    )
    shards(
        "queries",
        lambda x: {"id": query_ids[x.index].tolist(), "text": x.text.tolist()},
        strings("id", "text"),
    )
    qrels = Features(
        {
            "query-id": Value("string"),
            "corpus-id": Value("string"),
            "score": Value("int64"),
        }
    )
    shards(
        "qrels",
        lambda x: {
            "query-id": query_ids[x.index].tolist(),
            "corpus-id": corpus_ids[x.index].tolist(),
            "score": [1] * len(x),
        },
        qrels,
        size=10**9,
    )
    # kept out of the corpus so that it never reaches a model; e-mail-like screen names become the account id
    owner = [
        uid if re.search(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", n, re.I) else n
        for uid, n in zip(d.uid, d.unickname.map(urllib.parse.unquote_plus))
    ]
    attribution = pd.DataFrame(
        {
            "corpus-id": corpus_ids,
            "query-id": query_ids,
            "flickr_photo_id": d.photoid.astype(str),
            "owner_id": d.uid,
            "owner_name": owner,
            "page_url": d.pageurl.str.replace("http://", "https://"),
            "license": d.license,
            "license_url": d.license_url,
            "license_checked": d.checked,
        }
    )
    shards(
        "attribution",
        lambda x: attribution.loc[x.index].to_dict("list"),
        strings(*attribution.columns),
        size=10**9,
    )


def main(work: Path, out: Path) -> None:
    raw = work / "raw"
    for name, url in SOURCES.items():
        curl(url, raw / name)

    candidates = work / "candidates.parquet"
    if not candidates.exists():
        mine(yfcc_videos(raw, work / "yfcc_videos.parquet"), raw).to_parquet(candidates)
    selection = work / "selection.parquet"
    if not selection.exists():
        media_checks(pd.read_parquet(candidates), work).to_parquet(selection)
    d = pd.read_parquet(selection)
    print("after media checks", len(d))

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

    ocr_cache = work / "ocr"
    ocr_cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        list(
            ex.map(
                ocr_frames,
                [(h, v, ocr_cache) for h, v in zip(d.id, d.video)],
                chunksize=4,
            )
        )
    hits = pd.Series(
        [
            query_words_on_screen(t, ocr_cache / f"{h}.json")
            for t, h in zip(d.text, d.id)
        ],
        index=d.index,
    )
    review = pd.read_csv(
        Path(__file__).parent / "review_decisions.tsv", sep="\t", comment="#", dtype=str
    )
    photo_ids = d.photoid.astype(str)
    assert photo_ids[hits == 1].isin(review.flickr_photo_id).all(), (
        "review the one-word hits first"
    )
    dropped_by_review = review.flickr_photo_id[review.decision == "drop"]
    d = d[(hits < 2) & ~photo_ids.isin(dropped_by_review)]
    print("final", len(d))
    assert d.uid.is_unique and d.text.is_unique

    write_dataset(d.sort_values("id").reset_index(drop=True), out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
