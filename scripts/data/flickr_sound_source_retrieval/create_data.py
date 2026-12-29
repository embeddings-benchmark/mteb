"""Photo of a sound source <-> Flickr video in which the source is heard (YFCC100M videos, Open Images photos).

    python create_data.py scan        # stream the YFCC100M table, keep the rows of videos
    python create_data.py candidates  # uploader text names a source next to a sound word
    python create_data.py download    # original videos, one request at a time
    python create_data.py photos      # candidate photos with a human-verified Open Images label
    python checks.py ...              # model checks on a GPU, see checks.py (written to WORK/checks/)
    python create_data.py select      # apply the rules below and review.csv, write WORK/decisions.csv (looks up licences)
    python create_data.py export      # clips, photos and the two datasets in mteb layout

review.csv is the second look at stills by Claude Opus 5.6 with the prompt in review_prompt.md. It is stored with the
dataset on the Hub.
Needs ffmpeg on the PATH. Every random choice uses the hash of the item id, so a rerun gives the same files.
"""

import collections
import csv
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

from huggingface_hub import hf_hub_download
from sources import INSTRUMENTS, SOUND, SOURCES

W = os.environ.get("WORK", "work")
TABLE = "https://multimedia-commons.s3.amazonaws.com/tools/etc/yfcc100m_dataset.sql"
BUCKET = "https://multimedia-commons.s3.amazonaws.com/"
OPEN_IMAGES = "https://open-images-dataset.s3.amazonaws.com/"
OI_META = "https://storage.googleapis.com/openimages/"

RARE = [
    "Wind chime",
    "Chainsaw",
    "Church bell",
    "Pigeons and doves",
]  # under 60 photos in the test and validation splits
PHOTO_CANDIDATES = 40  # per source, before the vision check

CHILD_VOICE = 0.3  # low on purpose: home videos, so a possible child's voice is enough to leave the clip out
TAGGER_YES, LISTENER_YES = 0.1, 0.5  # both needed for a source that the uploader names
TAGGER_STRONG, LISTENER_STRONG = (
    0.3,
    0.8,
)  # both needed for a source that the uploader does not name
# The tagger has no own class for these, so it can support a named source but not find an unnamed one.
GENERIC = {
    s
    for s, v in SOURCES.items()
    if re.search(r"(^|\|)(Animal|Bird|Engine)(\||$)", v[3])
}
# Sources that a model mixes up: when one is named and confirmed, the other is not taken as a second source.
MIXED_UP = [
    {"dog", "wolf or coyote"},
    {"dog", "sea lion or seal"},
    {"frog or toad", "cricket or cicada"},
    {"thunderstorm", "fireworks"},
    {"fireworks", "cannon"},
    {"thunderstorm", "cannon"},
    {"church bell", "wind chime"},
    {"stream or waterfall", "sea waves"},
    {"airplane", "helicopter"},
    {"cattle", "elk"},
    {"horse", "donkey"},
    {"train", "ship"},
    {"bee", "cricket or cicada"},
    {"cattle", "wind chime"},
    {"airplane", "motorcycle"},
]
NOT_ANIMALS = {
    "train",
    "airplane",
    "helicopter",
    "tractor",
    "motorcycle",
    "emergency vehicle",
    "ship",
    "church bell",
    "wind chime",
    "thunderstorm",
    "stream or waterfall",
    "sea waves",
    "fireworks",
    "cannon",
    "chainsaw",
    "clock",
}
# Clips of one uploader often show the same place or animal (one uploader has over 200 videos of bells), so a model
# could match the place instead of the source. Without a cap per source, cat, bell, thunder and dog are most of the corpus.
PER_UPLOADER_SOURCE, PER_UPLOADER, PER_SOURCE = 2, 4, 20  # videos
PHOTOS_PER_SOURCE = 10  # every photo of a source has the same relevant videos, so more photos add little
MIN_VIDEOS, MIN_UPLOADERS, MIN_PHOTOS = (
    3,
    2,
    3,
)  # a source needs several videos that are not by one person
DARK, STILL = 25, 0.3  # mean luma and mean frame difference, of 255
ALLOWED = {"by", "by-sa", "by-nc", "by-nc-sa"}


def load(name):
    with open(f"{W}/{name}") as f:
        return json.load(f)


def save(name, x):
    os.makedirs(os.path.dirname(f"{W}/{name}"), exist_ok=True)
    with open(f"{W}/{name}", "w") as f:
        json.dump(x, f, indent=0, ensure_ascii=False)


def order(x):
    """Fixed pseudo-random order."""
    return hashlib.md5(("sound-source:" + str(x)).encode()).hexdigest()


def fetch(url, path):
    """One polite request at a time; a refusal stops the script, a missing file is reported by the caller."""
    if os.path.exists(path):
        return True
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def scan():
    """Stream the 65 GB SQLite file without storing it. Text fields are url-encoded ASCII."""
    size, step, pos, tail = 65644027904, 2**26, 0, b""
    link = re.compile(
        rb"http://www\.flickr\.com/videos/[^/\s]+/\d+/play/orig/[0-9a-f]{10}"
    )
    lic = re.compile(
        rb"([\x20-\x7e]*?License)(http://creativecommons\.org/licenses/[a-z-]+/[\d.]+/)"
    )
    os.makedirs(f"{W}/src", exist_ok=True)
    with open(f"{W}/src/yfcc_videos.tsv", "w") as out:
        while pos < size:
            req = urllib.request.Request(
                TABLE, headers={"Range": f"bytes={pos}-{min(size, pos + step) - 1}"}
            )
            block = urllib.request.urlopen(req, timeout=120).read()
            data, last = tail + block, 0
            for m in link.finditer(data):
                q = lic.match(data, m.end())
                if not q:
                    continue
                head = re.split(
                    rb"[^\x20-\x7e]", data[max(last, m.start() - 30000) : m.start()]
                )[-1]
                i = head.rfind(b"http://www.flickr.com/videos/")
                out.write(
                    "\t".join(
                        x.decode() for x in (head[:i], head[i:], m.group(), *q.groups())
                    )
                    + "\n"
                )
                last = q.end()
            tail = data[max(last, len(data) - 20000) :]
            pos += len(block)


def bucket_key(url):
    """Multimedia Commons names a file by the md5 of its URL, without the leading zero of each byte."""
    k = "".join(f"{b:x}" for b in hashlib.md5(url.encode()).digest())
    return f"data/videos/mp4/{k[:3]}/{k[3:6]}/{k}.mp4"


def candidates():
    sound, instrument = (
        re.compile(rf"\b(?:{SOUND})\b", re.I),
        re.compile(rf"\b(?:{INSTRUMENTS})\b", re.I),
    )
    weak = re.compile(
        r"^(play(s|ed|ing)?|songs?|crows?|horns?|drumming|boom)$", re.I
    )  # also used for things not heard
    noun = {s: re.compile(rf"\b(?:{v[0]})\b", re.I) for s, v in SOURCES.items()}
    name = {s: re.compile(rf"\b(?:{v[1]})\b", re.I) for s, v in SOURCES.items() if v[1]}
    out, n = {}, collections.Counter()
    for line in open(f"{W}/src/yfcc_videos.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) != 5:
            continue
        n["videos"] += 1
        if "-nd" in p[4]:
            continue
        m = re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d(\d{10})(.*)$", p[0])
        text = urllib.parse.unquote_plus(m.group(2) if m else p[0])
        text = re.sub(r"<[^>]*>|https?://\S+|www\.\S+", " ", text).strip()
        if len(text) > 600:  # long texts mention many things
            continue
        found = []
        for s in SOURCES:
            hit = bool(s in name and name[s].search(text))
            for m in noun[s].finditer(text):
                near = [
                    x.group()
                    for x in sound.finditer(text[max(0, m.start() - 45) : m.end() + 45])
                ]
                hit = hit or any(
                    x.lower() != m.group().lower() and not weak.match(x) for x in near
                )
            if hit:
                found.append(s)
        if not found:
            continue
        n["text match"] += 1
        if instrument.search(text):
            n["dropped: text names an instrument"] += 1
            continue
        uid, vid = p[1].split("/")[4:6]
        out[vid] = {
            "uid": uid,
            "text": " ".join(text.split()),
            "matched": found,
            "license": p[4],
            "key": bucket_key(p[2]),
            "page": f"https://www.flickr.com/photos/{uid}/{vid}/",
        }
    save("candidates.json", out)
    save("candidates_counts.json", n)
    print(
        n,
        len(out),
        collections.Counter(
            s for x in out.values() for s in x["matched"]
        ).most_common(),
    )


def download():
    os.makedirs(f"{W}/raw", exist_ok=True)
    cand, missing = load("candidates.json"), []
    for vid in sorted(cand, key=order):
        if not fetch(BUCKET + cand[vid]["key"], f"{W}/raw/{vid}.mp4"):
            missing.append(vid)
    save("missing.json", missing)
    print("missing", len(missing))


def rows(url, path):
    """CSV rows of an Open Images list: from a local copy, or streamed (the training lists are 2.7 GB each)."""
    if os.path.exists(path):
        yield from csv.DictReader(open(path, newline="", encoding="utf-8"))
    else:
        with urllib.request.urlopen(url, timeout=120) as r:
            yield from csv.DictReader(line.decode("utf-8") for line in r)


def photos():
    """Photos whose human-verified labels name exactly one of our sources; the training split only for rare classes."""
    for d in ("src", "photos"):
        os.makedirs(f"{W}/{d}", exist_ok=True)
    fetch(OI_META + "v7/oidv7-class-descriptions.csv", f"{W}/src/oi_classes.csv")
    names = {
        r[1]: r[0]
        for r in csv.reader(open(f"{W}/src/oi_classes.csv", encoding="utf-8"))
    }
    want = {names[c]: s for s, v in SOURCES.items() for c in v[2]}
    rare = {names[c] for c in RARE}
    label, info = collections.defaultdict(set), {}
    lists = {
        "test": (
            "v7/oidv7-test-annotations-human-imagelabels.csv",
            "2018_04/test/test-images-with-rotation.csv",
        ),
        "validation": (
            "v7/oidv7-val-annotations-human-imagelabels.csv",
            "2018_04/validation/validation-images-with-rotation.csv",
        ),
        "train": (
            "v7/oidv7-train-annotations-human-imagelabels.csv",
            "v6/oidv6-train-images-with-labels-with-rotation.csv",
        ),
    }
    for split, (labels, images) in lists.items():
        local, found = (
            {"validation": "val"}.get(split, split),
            collections.defaultdict(set),
        )
        for r in rows(OI_META + labels, f"{W}/src/oi_{local}_labels.csv"):
            if r["LabelName"] in want and float(r["Confidence"]) == 1:
                found[r["ImageID"]].add(r["LabelName"])
        if split == "train":
            found = {i: v for i, v in found.items() if v & rare}
        for r in rows(OI_META + images, f"{W}/src/oi_{local}_images.csv"):
            if r["ImageID"] in found:
                i = r["ImageID"]
                label[i] = {want[x] for x in found[i]}
                info[i] = {
                    "split": split,
                    "author": r["Author"],
                    "author_url": r["AuthorProfileURL"],
                    "title": r["Title"],
                    "page": r["OriginalLandingURL"],
                    "license": r["License"],
                }
    per_source, out, authors = collections.Counter(), {}, set()
    for i in sorted(info, key=order):
        if (
            len(label[i]) != 1
            or info[i]["license"] != "https://creativecommons.org/licenses/by/2.0/"
        ):
            continue
        s = next(iter(label[i]))
        if per_source[s] == PHOTO_CANDIDATES or (s, info[i]["author_url"]) in authors:
            continue
        if fetch(f"{OPEN_IMAGES}{info[i]['split']}/{i}.jpg", f"{W}/photos/{i}.jpg"):
            per_source[s] += 1
            authors.add((s, info[i]["author_url"]))
            out[i] = {"source": s, **info[i]}
    save("photo_candidates.json", out)
    print(len(out), per_source)


def flickr(page):
    """Current author and licence from Flickr's public oEmbed; None if the page is gone or private."""
    path = f"{W}/oembed.json"
    seen = load("oembed.json") if os.path.exists(path) else {}
    if page not in seen:
        try:
            u = (
                "https://www.flickr.com/services/oembed/?format=json&url="
                + urllib.parse.quote(page, safe="")
            )
            with urllib.request.urlopen(u, timeout=60) as r:
                x = json.load(r)
            seen[page] = {
                k: x.get(k)
                for k in (
                    "title",
                    "author_name",
                    "author_url",
                    "license",
                    "license_url",
                )
            }
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            seen[page] = None
        save("oembed.json", seen)
        time.sleep(0.5)
    return seen[page]


def licence_ok(x):
    m = re.search(
        r"creativecommons\.org/licenses/([a-z-]+)/", (x or {}).get("license_url") or ""
    )
    return bool(m and m.group(1) in ALLOWED)


def in_text(s, text):
    """The text contains a noun or a sound name of source s."""
    return bool(
        re.search(rf"\b(?:{SOURCES[s][0]}|{SOURCES[s][1] or '(?!x)x'})\b", text, re.I)
    )


def dhash(grey):
    """Row-wise gradient signs of an image given as a 2-d array."""
    import numpy as np

    h, w = grey.shape
    small = grey[: h // 8 * 8, : w // 9 * 9].reshape(8, h // 8, 9, w // 9).mean((1, 3))
    return np.diff(small, axis=1) > 0


def select():
    import numpy as np
    from PIL import Image

    cand, tag = load("candidates.json"), load("checks/tagger.json")
    path = hf_hub_download(
        "mteb/FlickrSoundSourceI2VARetrieval", "review.csv", repo_type="dataset"
    )
    with open(path, newline="") as f:
        review = {x["id"]: x for x in csv.DictReader(f)}
    text, win, clip, ear = (
        load(f"checks/{x}.json") for x in ("texts", "windows", "clips", "listener")
    )
    reason, labels, added, hashes = {}, {}, {}, {}

    def video_reason(v):
        t = text.get(v)
        if v not in tag:
            return "no file, or no soundtrack of 2 s"
        if (
            not t
            or not t["heard"]
            or any(
                s not in cand[v]["matched"] and not in_text(s, cand[v]["text"])
                for s in t["heard"]
            )
        ):
            return "text does not say that a source is heard"
        if t["added_or_played_back"]:
            return "text suggests added or played-back sound"
        c, w, e = clip.get(v), win[v], ear[v]
        if not c:
            return "no readable frames"
        g = np.load(f"{W}/grey/{v}.npy")[
            int(w["start"] * 2) : int((w["start"] + w["seconds"]) * 2)
        ].astype(float)
        if len(g) < 4 or c["too_dark"] or g.mean() < DARK:
            return "near-black picture"
        if np.abs(np.diff(g, axis=0)).mean() < STILL or c["still"]:
            return "still picture, slideshow, screen recording or animation"
        if (
            c["instrument"]
            or e["_music"] >= LISTENER_YES
            or w["tagger"]["_music"] >= 0.5
        ):
            return "music"
        if c["child"]:
            return "recognisable child"
        if e["_child"] >= CHILD_VOICE:
            return "a child may be heard"
        named = t["heard"]
        if any(in_text(s, c["screen_text"]) for s in named):
            return "on-screen text names the source"
        if any(w["tagger"][s] < TAGGER_YES or e[s] < LISTENER_YES for s in named):
            return "named source not confirmed by both audio models"
        extra = []
        for s in SOURCES:
            if s in named or any({s, n} in MIXED_UP for n in named):
                continue
            if (
                s in GENERIC - NOT_ANIMALS and set(named) - NOT_ANIMALS
            ):  # the named animal explains "Animal" or "Bird"
                continue
            a, b = w["tagger"][s] >= TAGGER_STRONG, e[s] >= LISTENER_STRONG
            if a and b and s not in GENERIC:
                extra.append(s)
            elif (a and s not in GENERIC) or (b and w["tagger"][s] >= TAGGER_YES):
                return "another source is possibly heard"
        if review.get(v, {}).get("decision") == "remove":
            return "review: " + review[v]["code"]
        labels[v], added[v] = sorted(named + extra), extra
        hashes[v] = [dhash(x) for x in g[np.linspace(0, len(g) - 1, 8).astype(int)]]
        return None

    for v in cand:
        reason[v] = video_reason(v)
    by_uploader, by_both, by_source, kept = (
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        [],
    )
    for v in sorted((v for v in cand if not reason[v]), key=order):
        u = cand[v]["uid"]
        near = lambda k: (
            np.mean([(a != b).mean() for a, b in zip(hashes[v], hashes[k])]) < 0.1
        )
        same = lambda k: (
            u == cand[k]["uid"]
            and difflib.SequenceMatcher(None, cand[v]["text"], cand[k]["text"]).ratio()
            > 0.8
        )
        if any(near(k) or same(k) for k in kept):
            reason[v] = "near-duplicate of a kept video"
        elif by_uploader[u] >= PER_UPLOADER or any(
            by_both[u, s] >= PER_UPLOADER_SOURCE for s in labels[v]
        ):
            reason[v] = "uploader cap"
        elif all(by_source[s] >= PER_SOURCE for s in labels[v]):
            reason[v] = "source cap"
        elif not licence_ok(flickr(cand[v]["page"])):
            reason[v] = "gone from Flickr, or licence no longer allowed"
        else:
            kept.append(v)
            by_uploader[u] += 1
            by_source.update(labels[v])
            by_both.update((u, s) for s in labels[v])

    photo, look = load("photo_candidates.json"), load("checks/photos.json")
    uids, names = (
        {cand[v]["uid"] for v in cand},
        {flickr(cand[v]["page"])["author_name"].casefold() for v in kept},
    )
    photo_reason, chosen, seen = {}, collections.defaultdict(list), []
    for i in sorted(photo, key=order):
        p, a = photo[i], look.get(i)
        if not a:
            r = "no answer from the vision model"
        elif not a["main_subject"] or not a["real"]:
            r = "source is not the clear main subject, or not a real one"
        elif a["others"]:
            r = "another source is visible"
        elif a["child"]:
            r = "recognisable child"
        elif a["names_source"]:
            r = "text in the photo names the source"
        elif p["author"].casefold() in names or any(
            u in p["page"] + p["author_url"] for u in uids
        ):
            r = "photographer also uploaded a video"
        elif review.get(i, {}).get("decision") == "remove":
            r = "review: " + review[i]["code"]
        elif len(chosen[p["source"]]) >= PHOTOS_PER_SOURCE:
            r = "photo cap"
        else:
            h = dhash(
                np.asarray(
                    Image.open(f"{W}/photos/{i}.jpg").convert("L").resize((72, 64)),
                    float,
                )
            )
            if any((h != k).mean() < 0.12 for k in seen):
                r = "near-duplicate of a kept photo"
            elif by_source[p["source"]] and not licence_ok(flickr(p["page"])):
                r = "gone from Flickr, or licence no longer allowed"
            else:
                r = None
                seen.append(h)
                chosen[p["source"]].append(i)
        photo_reason[i] = r

    # A source needs several videos, uploaders and photos. A video with a source that fails this has an unusable label.
    while True:
        n = collections.Counter(s for v in kept for s in labels[v])
        up = collections.defaultdict(set)
        for v in kept:
            for s in labels[v]:
                up[s].add(cand[v]["uid"])
        ok = {
            s
            for s in n
            if n[s] >= MIN_VIDEOS
            and len(up[s]) >= MIN_UPLOADERS
            and len(chosen[s]) >= MIN_PHOTOS
        }
        bad = [v for v in kept if not set(labels[v]) <= ok]
        if not bad:
            break
        for v in bad:
            reason[v] = "source has too few videos, uploaders or photos"
        kept = [v for v in kept if v not in bad]
    for i, r in photo_reason.items():
        if not r and photo[i]["source"] not in ok:
            photo_reason[i] = "source has too few videos, uploaders or photos"

    out = {"videos": {}, "photos": {}}
    for v in cand:
        x = {"page": cand[v]["page"], "keep": not reason[v], "reason": reason[v]}
        if text.get(v):
            x["text_model"] = text[v]
        if v in clip:
            x["clip_model"] = clip[v]
        if v in win:
            x |= {"clip_start": win[v]["start"], "clip_seconds": win[v]["seconds"]}
            x["sound"] = {
                s: [win[v]["tagger"][s], ear[v][s]]
                for s in ear[v]
                if s in win[v]["tagger"]
                and (
                    s in text[v]["heard"]
                    or win[v]["tagger"][s] >= 0.3
                    or ear[v][s] >= 0.5
                )
            }
        if not reason[v]:
            x |= {"labels": labels[v], "labels_added": added[v]}
        out["videos"][v] = x
    for i in photo:
        out["photos"][i] = {
            "page": photo[i]["page"],
            "source": photo[i]["source"],
            "keep": not photo_reason[i],
            "reason": photo_reason[i],
            "photo_model": look.get(i),
        }
    save("decisions.json", out)
    with open(f"{W}/decisions.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "id", "decision", "reason", "sources"])
        w.writerows(
            [
                "video",
                v,
                "remove" if reason[v] else "keep",
                reason[v],
                "|".join(labels[v]) if not reason[v] else "",
            ]
            for v in cand
        )
        w.writerows(
            [
                "photo",
                i,
                "remove" if photo_reason[i] else "keep",
                photo_reason[i],
                photo[i]["source"],
            ]
            for i in photo
        )
    print(
        "videos",
        len(kept),
        "labels",
        sum(len(labels[v]) for v in kept),
        "added",
        sum(len(added[v]) for v in kept),
        "uploaders",
        len({cand[v]["uid"] for v in kept}),
        "photos",
        sum(not r for r in photo_reason.values()),
        "sources",
        len(ok),
    )
    print(collections.Counter(r for r in reason.values() if r).most_common())
    print(collections.Counter(r for r in photo_reason.values() if r).most_common())
    print(
        {s: (n[s], len(up[s]), len(chosen[s])) for s in sorted(ok, key=lambda s: -n[s])}
    )
    chosen_ids = [*kept, *(i for i, r in photo_reason.items() if not r)]
    if missing := [i for i in chosen_ids if i not in review]:
        raise SystemExit(f"not in review.csv: {missing}")


def export():
    """Two datasets with the same items: photo -> video + audio, and video + audio -> photo."""
    import io

    import PIL.Image
    import PIL.ImageOps
    from datasets import Audio, Dataset, Features, Image, Value, Video

    d, cand, photo = (
        load("decisions.json"),
        load("candidates.json"),
        load("photo_candidates.json"),
    )
    videos = sorted((v for v, x in d["videos"].items() if x["keep"]), key=order)
    photos = sorted((i for i, x in d["photos"].items() if x["keep"]), key=order)
    os.makedirs(f"{W}/clips", exist_ok=True)
    for v in videos:
        x, out = d["videos"][v], f"{W}/clips/{v}"
        cut = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(x["clip_start"]),
            "-t",
            str(x["clip_seconds"]),
            "-i",
            f"{W}/raw/{v}.mp4",
            "-map_metadata",
            "-1",
        ]
        if not os.path.exists(out + ".wav"):
            subprocess.run(
                [
                    *cut,
                    "-an",
                    "-vf",
                    "fps=15,scale=-2:360",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    out + ".mp4",
                ],
                check=True,
            )
            subprocess.run(
                [
                    *cut,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    out + ".wav",
                ],
                check=True,
            )
    # opaque ids, no link to Flickr or to the source in what a model sees
    vid = {v: f"video-{n:04d}" for n, v in enumerate(videos)}
    pid = {i: f"photo-{n:04d}" for n, i in enumerate(photos)}
    read = lambda path, name: {"bytes": open(path, "rb").read(), "path": name}
    vrows = [
        {
            "id": vid[v],
            "video": read(f"{W}/clips/{v}.mp4", vid[v] + ".mp4"),
            "audio": read(f"{W}/clips/{v}.wav", vid[v] + ".wav"),
        }
        for v in videos
    ]

    def picture(i):  # upright RGB, at most 1024 px, without the camera's metadata
        im, buf = (
            PIL.ImageOps.exif_transpose(PIL.Image.open(f"{W}/photos/{i}.jpg")).convert(
                "RGB"
            ),
            io.BytesIO(),
        )
        im.thumbnail((1024, 1024))
        im.save(buf, "JPEG", quality=92)
        return {"bytes": buf.getvalue(), "path": pid[i] + ".jpg"}

    prows = [{"id": pid[i], "image": picture(i)} for i in photos]
    pairs = [
        (pid[i], vid[v])
        for i in photos
        for v in videos
        if d["photos"][i]["source"] in d["videos"][v]["labels"]
    ]
    meta = []
    for i in photos:
        f = flickr(photo[i]["page"])
        meta.append(
            {
                "id": pid[i],
                "kind": "photo",
                "sources": [photo[i]["source"]],
                "sources_not_in_text": [],
                "sources_visible": [photo[i]["source"]],
                "page": photo[i]["page"],
                "author": f["author_name"],
                "title": photo[i]["title"],
                "license": f["license"],
                "license_url": f["license_url"],
                "origin": f"Open Images {photo[i]['split']} {i}",
                "clip_start": None,
                "clip_seconds": None,
                "changes": "scaled to at most 1024 px, metadata removed",
            }
        )
    for v in videos:
        f, x = flickr(cand[v]["page"]), d["videos"][v]
        meta.append(
            {
                "id": vid[v],
                "kind": "video",
                "sources": x["labels"],
                "sources_not_in_text": x["labels_added"],
                "sources_visible": x["clip_model"]["visible"],
                "page": cand[v]["page"],
                "author": f["author_name"],
                "title": f["title"],
                "license": f["license"],
                "license_url": f["license_url"],
                "origin": "YFCC100M " + cand[v]["key"],
                "clip_start": x["clip_start"],
                "clip_seconds": x["clip_seconds"],
                "changes": "cut, scaled to 360 px, 15 fps, H.264; soundtrack stored apart as 16 kHz mono",
            }
        )
    media = (
        {"id": Value("string"), "video": Video(), "audio": Audio(sampling_rate=16000)},
        {"id": Value("string"), "image": Image()},
    )
    for name, (q, qf), (c, cf), qrels in (
        ("FlickrSoundSourceI2VARetrieval", (prows, media[1]), (vrows, media[0]), pairs),
        (
            "FlickrSoundSourceVA2IRetrieval",
            (vrows, media[0]),
            (prows, media[1]),
            sorted((b, a) for a, b in pairs),
        ),
    ):
        for part, rows_, feats in (
            ("queries", q, qf),
            ("corpus", c, cf),
            ("metadata", meta, None),
            (
                "qrels",
                [{"query-id": a, "corpus-id": b, "score": 1} for a, b in qrels],
                None,
            ),
        ):
            os.makedirs(f"hf/{name}/{part}", exist_ok=True)
            Dataset.from_list(
                rows_, features=Features(feats) if feats else None
            ).to_parquet(f"hf/{name}/{part}/test-00000-of-00001.parquet")
        with open(f"hf/{name}/attribution.csv", "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "id",
                    "kind",
                    "title",
                    "author",
                    "license",
                    "license_url",
                    "page",
                    "origin",
                    "changes",
                ],
                extrasaction="ignore",
            )
            w.writeheader()
            w.writerows(meta)
    print(
        len(photos),
        "photos",
        len(videos),
        "videos",
        len(pairs),
        "pairs",
        f"{len(pairs) / len(photos):.1f} videos per photo, {len(pairs) / len(videos):.1f} photos per video",
    )


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        globals()[stage]()
