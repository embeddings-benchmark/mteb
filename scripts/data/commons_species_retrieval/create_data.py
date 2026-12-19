"""Build CommonsSpeciesI2VARetrieval and CommonsSpeciesVA2IRetrieval from Wikimedia Commons.

Wikidata links a species to a photo (P18), a video (P10) and a sound recording (P51). A photo query is relevant to
the videos (with their soundtrack) of the same species, and the reverse for VA2I. Photos are only kept when they are
by a different author than every video of the species.

    python create_data.py source    --work-dir WORK   # Wikidata: taxa with a video, their taxonomy and names
    python create_data.py meta      --work-dir WORK   # Commons API: author, uploader, licence, sha1, size, duration
    python create_data.py select    --work-dir WORK   # metadata filters and caps -> list of files to download
    python create_data.py download  --work-dir WORK
    python create_data.py transcode --work-dir WORK   # 30 s of video at 360p/15 fps + 16 kHz mono WAV; photos to JPEG
    python analyze.py --work-dir WORK frames decode audio asr ocr embed   # on a GPU
    python create_data.py export    --work-dir WORK   # content filters and review decisions -> WORK/dataset/<task>

`decisions.csv` holds the keep/remove decisions (made by a vision-language model) for the files and near-duplicate pairs that the automatic
checks flagged, and `attribution_overrides.json` authors read from file pages whose author field is unusable.
Wikidata and Commons change over time, so a rebuild will not give exactly the same files.
"""

import argparse
import collections
import csv
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
W = SRC = CACHE = RAW = MEDIA = None  # set from --work-dir
UA = {"User-Agent": "mteb-dataset-build/1.0 (python-urllib)"}


def jload(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default


def jdump(o, p):
    json.dump(o, open(p + ".tmp", "w"), ensure_ascii=False)
    os.replace(p + ".tmp", p)


def http_json(url, pace=7.0):
    """One API request, then a pause: Wikimedia answers HTTP 429 above about ten requests a minute."""
    for k in range(10):
        try:
            req = urllib.request.Request(url, headers=UA)
            d = json.load(urllib.request.urlopen(req, timeout=90))
            time.sleep(pace)
            return d
        except Exception as e:
            code = getattr(e, "code", None)
            wait = dict(getattr(e, "headers", None) or {}).get("retry-after")
            print("  http", type(e).__name__, code, "retry-after", wait, flush=True)
            if code == 429:
                time.sleep(max(60, int(wait)) if str(wait or "").isdigit() else 120)
            else:
                time.sleep(10 * (k + 1))
    raise RuntimeError("request failed: " + url[:200])


# ---------------------------------------------------------------------------- source
RANKS = {
    "Q34740": "genus",
    "Q35409": "family",
    "Q36602": "order",
    "Q37517": "class",
    "Q38348": "phylum",
    "Q36732": "kingdom",
}
QUERIES = {
    "photo_video": "SELECT ?i ?v ?img WHERE { ?i wdt:P225 ?nm; wdt:P10 ?v; wdt:P18 ?img }",
    "sound_video": "SELECT ?i ?v ?a WHERE { ?i wdt:P225 ?nm; wdt:P10 ?v; wdt:P51 ?a }",
}
LANGS = "en|de|nl|fr|es|it|pt|sv|da|nb|fi|pl|cs|ru|ja|zh|et|ca|hu|tr|id|af|mul"


def sparql(q):
    url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": q})
    headers = {**UA, "Accept": "application/sparql-results+json"}
    for _ in range(8):
        try:
            req = urllib.request.Request(url, headers=headers)
            return json.load(urllib.request.urlopen(req, timeout=180))["results"][
                "bindings"
            ]
        except urllib.error.HTTPError as e:
            time.sleep(90 if e.code == 429 else 30)
        except Exception:
            time.sleep(30)
    raise RuntimeError("sparql failed")


def wd_entities(ids):
    """Taxon name, rank, parent, names and media statements of Wikidata items (cached)."""
    cache = jload(f"{CACHE}/wd_entities.json", {})
    todo = [i for i in dict.fromkeys(ids) if i not in cache]
    for k in range(0, len(todo), 50):
        q = {
            "action": "wbgetentities",
            "format": "json",
            "ids": "|".join(todo[k : k + 50]),
            "props": "claims|labels|aliases",
            "languages": LANGS,
        }
        d = http_json("https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(q))
        for qid, e in d.get("entities", {}).items():
            qid = e.get("redirects", {}).get("from", qid)
            if "missing" in e:
                continue
            claims = e.get("claims", {})

            def val(p):
                return [
                    s["mainsnak"]["datavalue"]["value"]
                    for s in claims.get(p, [])
                    if s["mainsnak"].get("datavalue") and s.get("rank") != "deprecated"
                ]

            names = {v["value"] for v in e.get("labels", {}).values()}
            names |= {a["value"] for a in sum(e.get("aliases", {}).values(), [])}
            names |= {
                v["text"] for v in val("P1843") if v.get("language") in LANGS.split("|")
            }
            cache[qid] = {
                "name": (val("P225") or [None])[0],
                "rank": [v["id"] for v in val("P105")],
                "parent": [v["id"] for v in val("P171")],
                "en": e.get("labels", {}).get("en", {}).get("value"),
                "names": sorted(names),
            }
        for qid in todo[k : k + 50]:
            cache.setdefault(
                qid, {"name": None, "rank": [], "parent": [], "en": None, "names": []}
            )
        jdump(cache, f"{CACHE}/wd_entities.json")
    return cache


def stage_source():
    for name, q in QUERIES.items():
        p = f"{SRC}/{name}.json"
        if not os.path.exists(p):
            jdump([{k: v["value"] for k, v in b.items()} for b in sparql(q)], p)
            time.sleep(65)  # the query service allows about one request per minute
    taxa = sorted(
        {r["i"].rsplit("/", 1)[1] for n in QUERIES for r in jload(f"{SRC}/{n}.json")}
    )
    # walk the parent taxon chain (P171) up to the kingdom
    ent, frontier = {}, taxa
    while frontier:
        ent = wd_entities(frontier)
        frontier = sorted({p for e in ent.values() for p in e["parent"]} - set(ent))
    out = {}
    for t in taxa:
        lineage, cur, seen = {}, t, set()
        while cur and cur not in seen:
            seen.add(cur)
            for r in ent[cur]["rank"]:
                if r in RANKS and RANKS[r] not in lineage and cur != t:
                    lineage[RANKS[r]] = ent[cur]["name"]
            cur = ent[cur]["parent"][0] if ent[cur]["parent"] else None
        out[t] = {**ent[t], "lineage": lineage}
    jdump(out, f"{SRC}/taxa.json")
    print("taxa", len(out))


# ------------------------------------------------------------------------------ meta
def title_of(u):
    return "File:" + urllib.parse.unquote(u.split("Special:FilePath/")[1]).replace(
        "_", " "
    )


def strip_html(s):
    return re.sub(
        r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))
    ).strip()


def source_rows():
    """(taxon, role, file title) for every Wikidata statement; role is video, image or sound."""
    out = set()
    for r in jload(f"{SRC}/photo_video.json"):
        t = r["i"].rsplit("/", 1)[1]
        out |= {(t, "video", title_of(r["v"])), (t, "image", title_of(r["img"]))}
    for r in jload(f"{SRC}/sound_video.json"):
        t = r["i"].rsplit("/", 1)[1]
        out |= {(t, "video", title_of(r["v"])), (t, "sound", title_of(r["a"]))}
    return sorted(out)


def find_md(md, key):
    for kv in md or []:
        if isinstance(kv, dict) and kv.get("name") == key:
            return kv.get("value")


def stage_meta():
    files = jload(f"{CACHE}/files.json", {})
    todo = [t for t in dict.fromkeys(r[2] for r in source_rows()) if t not in files]
    for k in range(0, len(todo), 25):
        batch = todo[k : k + 25]
        q = {
            "action": "query",
            "format": "json",
            "prop": "videoinfo",  # works for every file type
            "titles": "|".join(batch),
            "redirects": "1",
            "viprop": "url|size|mime|sha1|user|extmetadata|mediatype|timestamp|metadata|derivatives",
            "viurlwidth": "1280",
        }
        pages, alias, cont = {}, {}, {}
        while True:
            url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
                {**q, **cont}
            )
            d = http_json(url)
            for n in d["query"].get("normalized", []) + d["query"].get("redirects", []):
                alias[n["to"]] = alias.get(n["from"], n["from"])
            for p in d["query"]["pages"].values():
                pages.setdefault(p["title"], {}).update(p)
            if "continue" not in d:
                break
            cont = d["continue"]
        for title, p in pages.items():
            orig = alias.get(title, title)
            vi = (p.get("videoinfo") or [None])[0]
            if not vi:
                files[orig] = {"missing": True}
                continue
            em = {k: v.get("value") for k, v in vi.get("extmetadata", {}).items()}
            md = vi.get("metadata")
            has_audio = bool(find_md(md, "audio")) or bool(
                re.search(
                    r'"type", "value": "(Vorbis|Opus|Speex|FLAC)"',
                    json.dumps(md) if md else "",
                )
            )
            files[orig] = {
                "title": title,
                "url": vi["url"].split("?")[0],
                "thumburl": (vi.get("thumburl") or "").split("?")[0],
                "page": vi.get("descriptionurl"),
                "sha1": vi.get("sha1"),
                "mime": vi.get("mime"),
                "mediatype": vi.get("mediatype"),
                "size": vi.get("size"),
                "width": vi.get("width"),
                "height": vi.get("height"),
                "duration": vi.get("duration"),
                "uploader": vi.get("user"),
                "uploaded": vi.get("timestamp"),
                "artist": strip_html(em.get("Artist")),
                "artist_html": em.get("Artist"),
                "credit": strip_html(em.get("Credit")),
                "credit_html": em.get("Credit"),
                "attribution": strip_html(em.get("Attribution")),
                "license": em.get("LicenseShortName"),
                "license_url": em.get("LicenseUrl"),
                "date": strip_html(em.get("DateTimeOriginal")),
                "description": strip_html(em.get("ImageDescription"))[:600],
                "audio_meta": has_audio,
                "exif_date": find_md(md, "DateTimeOriginal"),
                "derivatives": [
                    {"h": x.get("height"), "src": x.get("src", "").split("?")[0]}
                    for x in vi.get("derivatives", [])
                ],
            }
        for t in batch:
            files.setdefault(t, {"missing": True})
        jdump(files, f"{CACHE}/files.json")
    print(
        "files",
        len(files),
        "missing",
        sum(1 for f in files.values() if f.get("missing")),
    )


# ---------------------------------------------------------------------------- select
SPECIES, SUBSPECIES = "Q7432", "Q68947"
LICENCE_OK = re.compile(
    r"^(CC BY(-SA)? \d(\.\d)?( [a-z]{2,3})?|CC0|Public domain|PD.*|No restrictions)$",
    re.I,
)
VIDEO_MIME = ("video/webm", "application/ogg", "video/ogg", "video/mpeg", "video/mp4")
PHOTO_MIME = ("image/jpeg", "image/png", "image/tiff")
# photos whose name suggests a frame taken from a video
DERIVED_NAME = re.compile(
    r"screenshot|screen shot|frame|still|snapshot|\.webm|\.ogv|\.ogg|\.mpg|\.mp4|\bvideo\b|\bfilm\b|\bclip\b",
    re.I,
)
# museum turntable videos of dead specimens
SPECIMEN_NAME = re.compile(
    r"specimen - video|Naturalis Biodiversity Center -|RMNH\.|ZMA\.", re.I
)
BOT = re.compile(r"bot\b|flickreview|upload wizard", re.I)
# a sample of 32 videos by this author all had the species name burned in
EXCLUDED_VIDEO_AUTHORS = {"wolfgangforstmeier"}
PER_TAXON = {"video": 3, "image": 3, "sound": 2}
AUTHOR_CAP = 50  # videos per author
THUMB_SIZES = (1280, 960, 500, 330)  # standard Commons thumbnail widths


def norm(s):
    return re.sub(r"[\W_]+", "", (s or "").casefold())


def hkey(title):
    return hashlib.sha1(title.encode()).hexdigest()


def author_of(f):
    """The Commons "Artist" field, else the credit line, else the uploader."""
    a = f.get("artist") or ""
    m = re.search(r"No machine-readable author provided\.\s*(.+?)\s+assumed", a)
    if m:
        return m.group(1)
    return (
        a
        or (f.get("credit") or "")[:160]
        or "uploader: " + (f.get("uploader") or "unknown")
    )


PAPER_ID = re.compile(
    r"\b(p(?:one|bio|gen|ntd|cbi|pat|med)\.\d{7})\b|\b(10\.\d{4,9}/[A-Za-z0-9.()_:;-]+?)(?:[./-][sgtfv]\d{1,4})?(?=[\s\"<,]|$)",
    re.I,
)


def identities(f):
    """Strings that identify who made or supplied a file: uploader, linked accounts, author, credit, source paper."""
    ids = set()
    if f.get("uploader") and not BOT.search(f["uploader"]):
        ids.add("u:" + norm(f["uploader"]))
    for field in ("artist_html", "credit_html"):
        h = urllib.parse.unquote(f.get(field) or "")
        for m in re.finditer(r"/wiki/User:([^\"/#?&]+)|title=User:([^\"/#?&]+)", h):
            ids.add("u:" + norm(m.group(1) or m.group(2)))
        for m in re.finditer(r"flickr\.com/(?:photos|people)/([^/\"\s<]+)", h):
            ids.add("flickr:" + m.group(1).lower())
        accounts = r"(?:youtube\.com/(?:channel/|user/|@)|vimeo\.com/|inaturalist\.org/(?:people|users)/)([^/\"\s<?]+)"
        for m in re.finditer(accounts, h):
            ids.add("acct:" + m.group(1).lower())
    # two files from the same journal article are the same source
    for text in (
        f.get("title") or "",
        urllib.parse.unquote(f.get("credit_html") or ""),
        f.get("description") or "",
    ):
        for m in PAPER_ID.finditer(text):
            ids.add("paper:" + (m.group(1) or m.group(2)).lower().rstrip("."))
    a = norm(author_of(f) if f.get("artist") else "")
    if len(a) >= 4 and a not in ("unknown", "unknownauthor", "anonymous", "seebelow"):
        ids.add("a:" + a[:40])
        ids.add("u:" + a)  # an author that is just a user name matches that uploader
    c = norm(f.get("credit"))
    if len(c) >= 6 and c not in (
        "ownwork",
        "selfmade",
        "selfphotographed",
        "flickr",
        "youtube",
        "inaturalist",
    ):
        ids.add("c:" + c[:40])
    if len(norm(f.get("attribution"))) >= 4:
        ids.add("a:" + norm(f["attribution"])[:40])
    return ids


def same_source(f, g):
    """True when two files may come from the same author, uploader or source."""
    a, b = identities(f), identities(g)
    if a & b:
        return True
    x = sorted((i[2:] for i in a if i[:2] == "a:"), key=len)
    y = sorted((i[2:] for i in b if i[:2] == "a:"), key=len)
    return any(len(p) >= 6 and (p in q or q in p) for p in x for q in y)


def taxon_table(files, drops):
    """Usable files per species or subspecies, after the metadata checks."""
    taxa = jload(f"{SRC}/taxa.json")
    species = {q for q, t in taxa.items() if SPECIES in t["rank"]}
    label = set()
    for q, t in sorted(taxa.items()):
        if q in species:
            label.add(q)
        elif SUBSPECIES in t["rank"] and t["parent"] and t["parent"][0] in species:
            drops["taxon: subspecies whose species is also in the source"] += 1
        elif SUBSPECIES in t["rank"]:
            label.add(q)
    use = collections.defaultdict(set)  # (role, title) -> taxa
    for q, role, title in source_rows():
        if q in label:
            use[(role, title)].add(q)
    by_sha = collections.defaultdict(set)
    for role, title in use:
        if not files.get(title, {}).get("missing"):
            by_sha[(role, files[title]["sha1"])].add(title)

    def problem(role, title, f):
        same = by_sha[(role, f["sha1"])]
        if len({q for t2 in same for q in use[(role, t2)]}) > 1:
            return "same file used for several taxa"
        if title != sorted(same)[0]:
            return "byte-identical duplicate"
        if not (f.get("license") and LICENCE_OK.match(f["license"].strip())):
            return "licence not CC BY / CC BY-SA / CC0 / public domain"
        if role == "video":
            if f["mediatype"] != "VIDEO" or f["mime"] not in VIDEO_MIME:
                return "not a video file"
            if (f.get("duration") or 0) < 3:
                return "shorter than 3 s"
            if SPECIMEN_NAME.search(title):
                return "museum specimen video"
        if role == "image":
            if f["mime"] not in PHOTO_MIME:
                return "not a raster photo"
            if DERIVED_NAME.search(title[5:].rsplit(".", 1)[0]):
                return "name suggests a video frame"
        if role == "sound":
            if f["mediatype"] != "AUDIO" or f["mime"] == "audio/midi":
                return "not a sound recording"
            if (f.get("duration") or 0) < 1:
                return "shorter than 1 s"

    out = {q: {"video": [], "image": [], "sound": []} for q in label}
    for (role, title), qs in sorted(use.items()):
        f = files.get(title, {"missing": True})
        why = "file missing on Commons" if f.get("missing") else problem(role, title, f)
        if why:
            drops[f"{role}: {why}"] += 1
        else:
            out[next(iter(qs))][role].append(title)
    return out


def plan():
    """Files used per taxon: at most PER_TAXON of each kind, photos and sounds by other authors than the videos."""
    files = jload(f"{CACHE}/files.json")
    drops = collections.Counter()
    table = taxon_table(files, drops)
    out = {}
    for q, t in sorted(table.items()):
        videos = []
        for v in sorted(t["video"], key=hkey):
            if not files[v]["audio_meta"] and not t["sound"]:
                drops["video: no audio track and no sound recording of the taxon"] += 1
            elif norm(author_of(files[v])) in EXCLUDED_VIDEO_AUTHORS:
                drops["video: author burns the species name into every video"] += 1
            else:
                videos.append(v)
        out[q] = {
            "video": videos,
            "image": sorted(t["image"], key=hkey),
            "sound": sorted(t["sound"], key=hkey),
        }
    # author cap: videos of taxa with a sound recording first, then in a fixed pseudo-random order
    by_author = collections.defaultdict(list)
    for q, t in out.items():
        for v in t["video"]:
            by_author[norm(author_of(files[v]))].append((not t["sound"], hkey(v), q, v))
    for videos in by_author.values():
        for _, _, q, v in sorted(videos)[AUTHOR_CAP:]:
            out[q]["video"].remove(v)
            drops["video: author cap"] += 1
    for q, t in out.items():
        t["video"] = t["video"][: PER_TAXON["video"]]
        if not t["video"]:
            t["image"], t["sound"] = [], []
        if not any(files[v]["audio_meta"] for v in t["video"]):
            t["image"] = []  # photos are only paired with videos that have a soundtrack
        for role in ("image", "sound"):
            keep = []
            for x in t[role]:
                if role == "image" and (files[x].get("width") or 0) < THUMB_SIZES[-1]:
                    drops["image: narrower than %d px" % THUMB_SIZES[-1]] += 1
                elif any(same_source(files[x], files[v]) for v in t["video"]):
                    drops[
                        f"{role}: same author, uploader or source as a video of the taxon"
                    ] += 1
                else:
                    keep.append(x)
            t[role] = keep[: PER_TAXON[role]]
    return out, drops


def stage_select():
    files = jload(f"{CACHE}/files.json")
    pl, drops = plan()
    # (priority, title, role): photo/video pairs before videos kept only as distractors
    sel = []
    for q, t in sorted(pl.items()):
        va = [v for v in t["video"] if files[v]["audio_meta"]]
        if t["image"] and va:
            sel += [(1 - bool(t["sound"]), v, "video") for v in va]
            sel += [(4, i, "image") for i in t["image"]]
        elif va:
            sel += [(3, v, "video") for v in va]
        if t["sound"] and t["video"]:
            sel += [(0, v, "video") for v in t["video"]] + [
                (2, a, "sound") for a in t["sound"]
            ]
    best = {}
    for pr, title, role in sel:
        best[(title, role)] = min(pr, best.get((title, role), 9))
    sel = [k for k, pr in sorted(best.items(), key=lambda kv: (kv[1], hkey(kv[0][0])))]
    jdump(sel, f"{CACHE}/download_list.json")
    for k, v in sorted(drops.items()):
        print(f"{v:5d}  {k}")
    print("files", collections.Counter(r for _, r in sel))


# -------------------------------------------------------------------------- download
BIG = 50e6  # larger originals are fetched as a Commons transcode


def pick_url(f, role):
    """Photos: a standard Commons thumbnail of at most 1280 px. Large videos and sounds: a transcode."""
    if role == "image":
        w = next((x for x in THUMB_SIZES if x <= (f.get("width") or 0)), None)
        if w and f["mime"] in ("image/jpeg", "image/png"):
            path = f["url"].split("/wikipedia/commons/")[1]
            name = path.rsplit("/", 1)[1]
            return (
                f"https://thumb.wikimedia.org/wikipedia/commons/thumb/{path}/{w}px-{name}",
                f"thumb{w}",
            )
        return (f["thumburl"] or f["url"]), (
            "thumb1280" if f["thumburl"] else "original"
        )
    if f["size"] > BIG:
        der = [d for d in f["derivatives"] if "/transcoded/" in d["src"]]
        if role == "video":
            der = sorted(
                (
                    d
                    for d in der
                    if d["h"] and d["h"] >= 360 and d["src"].endswith(".webm")
                ),
                key=lambda d: d["h"],
            )
            if der:
                return der[0]["src"], "transcode%dp" % der[0]["h"]
        elif der:
            return der[0]["src"], "transcode"
    return f["url"], "original"


def raw_path(f, role):
    return f"{RAW}/{role}/{f['sha1']}"


def fetch(url, path):
    """Download one file; on HTTP 429 wait as long as the server asks. Returns the HTTP status."""
    for _ in range(5):
        try:
            req = urllib.request.Request(url, headers=UA)
            with (
                urllib.request.urlopen(req, timeout=600) as r,
                open(path + ".part", "wb") as o,
            ):
                shutil.copyfileobj(r, o)
            os.replace(path + ".part", path)
            return 200
        except urllib.error.HTTPError as e:
            if e.code != 429:
                return e.code
            wait = e.headers.get("retry-after")
            time.sleep(min(1800, int(wait) + 5) if str(wait or "").isdigit() else 600)
        except Exception:
            time.sleep(60)
    return 0


def stage_download():
    """One file at a time, 8 s apart, as Wikimedia asks of bulk clients. Resumable."""
    files = jload(f"{CACHE}/files.json")
    log = jload(f"{CACHE}/download_log.json", {})
    for d in ("video", "image", "sound"):
        os.makedirs(f"{RAW}/{d}", exist_ok=True)
    for title, role in jload(f"{CACHE}/download_list.json"):
        f = files[title]
        path = raw_path(f, role)
        if os.path.exists(path) or log.get(title, {}).get("status") in (404, -1):
            continue
        url, kind = pick_url(f, role)
        status = fetch(url, path)
        if status == 404 and kind != "original":  # transcode not available
            url, kind = f["url"], "original"
            status = fetch(url, path)
        if status == 200 and kind == "original":
            with open(path, "rb") as fh:
                if hashlib.file_digest(fh, "sha1").hexdigest() != f["sha1"]:
                    os.remove(path)
                    status = -1
        log[title] = {"kind": kind, "status": status, "url": url}
        jdump(log, f"{CACHE}/download_log.json")
        time.sleep(8)
    print(collections.Counter(v["status"] for v in log.values()))


# ------------------------------------------------------------------------- transcode
CLIP = 30.0  # seconds kept from every video and sound: the centred window, which skips title cards and credits


def probe(path):
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "format=duration:stream=codec_type,duration",
            path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        d = json.loads(r.stdout)
    except ValueError:
        return None
    st = d.get("streams", [])
    dur = float(d.get("format", {}).get("duration") or 0) or max(
        [float(s.get("duration") or 0) for s in st] + [0]
    )
    return {
        "dur": dur,
        "video": any(s.get("codec_type") == "video" for s in st),
        "audio": any(s.get("codec_type") == "audio" for s in st),
    }


def ffmpeg(args, out, min_bytes):
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-nostdin", *args, out],
        capture_output=True,
    )
    return (
        r.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > min_bytes
    )


def stage_transcode():
    files = jload(f"{CACHE}/files.json")
    info = jload(f"{CACHE}/transcode.json", {})
    for d in ("video", "audio", "image", "sound"):
        os.makedirs(f"{MEDIA}/{d}", exist_ok=True)
    to_wav = "-vn -ac 1 -ar 16000 -c:a pcm_s16le".split()
    for title, role in jload(f"{CACHE}/download_list.json"):
        f = files[title]
        src = raw_path(f, role)
        key = f"{role}:{f['sha1']}"
        if key in info or not os.path.exists(src):
            continue
        rec = {"ok": False}
        if role == "image":
            scale = "scale='min(1024,iw)':'min(1024,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
            args = [
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                scale,
                "-pix_fmt",
                "yuvj420p",
                "-q:v",
                "3",
            ]
            rec["ok"] = ffmpeg(args, f"{MEDIA}/image/{f['sha1']}.jpg", 1000)
        elif (p := probe(src)) and p["dur"] > 0:
            start = max(0.0, (p["dur"] - CLIP) / 2)
            rec.update(src_dur=p["dur"], start=round(start, 3))
            seek = ["-ss", f"{start:.3f}", "-t", str(CLIP), "-i", src]
            if (
                p["dur"] > 6 * 3600
            ):  # broken timestamps: take the first 30 s that decode
                rec["start"] = None
                seek = ["-i", src, "-t", str(CLIP)]
            if role == "video":
                out = f"{MEDIA}/video/{f['sha1']}.mp4"
                scale = "scale='trunc(iw*sar*360/ih/2)*2':360,setsar=1,fps=15"
                args = "-map 0:v:0 -an -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -movflags +faststart"
                rec["ok"] = ffmpeg([*seek, "-vf", scale, *args.split()], out, 2000)
                wav = f"{MEDIA}/audio/{f['sha1']}.wav"
                # an audio stream without samples in the window counts as no audio track
                if (
                    p["audio"]
                    and not ffmpeg([*seek, "-map", "0:a:0", *to_wav], wav, 2000)
                    and os.path.exists(wav)
                ):
                    os.remove(wav)
            else:
                out = f"{MEDIA}/sound/{f['sha1']}.wav"
                rec["ok"] = ffmpeg([*seek, "-map", "0:a:0", *to_wav], out, 2000)
            if rec["ok"]:
                rec["dur"] = probe(out)["dur"]
        info[key] = rec
        jdump(info, f"{CACHE}/transcode.json")
    print(
        "transcoded",
        collections.Counter((k.split(":")[0], v["ok"]) for k, v in info.items()),
    )


# ---------------------------------------------------------------------------- export
# zero-shot media types (indices into analyze.ZS) that send a file to review
BAD_TYPES = {
    3: "dead museum specimen",
    4: "drawing or painting",
    5: "map, diagram or text",
    6: "microscope image",
    8: "people",
    9: "no organism visible",
    10: "animation or rendering",
    11: "title card",
}
DUP_FLAG = 0.80  # DINOv2 similarity from which a photo/video pair is reviewed (0.85 for two photos or two videos)
DUP_AUTO = 0.93  # pairs from here on are removed unless reviewed
NEAR_SILENT_DB = -50.0


def audio_class(r):
    """Coarse content of a soundtrack from loudness, AudioSet tags (AST) and voice activity."""
    s = r["ast_sel"]
    if r["rms_db"] < -90:
        return "digital silence"
    if r["p95_db"] < NEAR_SILENT_DB:
        return "near-silent"
    if (
        s["Speech"][1] >= 0.5
        or r["vad_sec"] >= 2.0
        or s["Narration, monologue"][1] >= 0.3
        or s["Conversation"][1] >= 0.3
    ):
        return "speech"
    if s["Music"][1] >= 0.4 or s["Singing"][1] >= 0.4:
        return "music"
    animal = (
        "Animal",
        "Bird",
        "Bird vocalization, bird call, bird song",
        "Insect",
        "Frog",
    )
    if max(s[k][1] for k in animal) >= 0.3:
        return "natural: animal sound tagged"
    if max(s["Wind"][1], s["Wind noise (microphone)"][1]) >= 0.3:
        return "natural: wind or microphone noise only"
    return "natural: other ambient sound"


def name_tokens(t):
    """Normalised names whose appearance in OCR text or a transcript names the species."""
    words = [w for w in (t.get("name") or "").split()]
    names = [t.get("name"), t.get("en"), *(t.get("names") or [])]
    return {norm(n) for n in words + names if n and len(norm(n)) >= 5}


def names_in(texts, tokens):
    import difflib

    joined = norm(" ".join(texts))
    hits = {tok for tok in tokens if tok in joined}
    for text in texts:
        nt = norm(text)
        if len(nt) >= 5:
            hits |= {
                tok
                for tok in tokens
                if abs(len(tok) - len(nt)) <= 3
                and difflib.SequenceMatcher(None, nt, tok).ratio() >= 0.8
            }
    return sorted(hits)


def content_flags(pl, files):
    """Automatic findings per "<role>:<sha1>": reasons to reject, reasons to review, and the soundtrack class."""
    import numpy as np

    taxa = jload(f"{SRC}/taxa.json")
    tr = jload(f"{CACHE}/transcode.json", {})
    dec = jload(f"{CACHE}/an_decode.json", {})
    au = jload(f"{CACHE}/an_audio.json", {})
    asr = jload(f"{CACHE}/an_asr.json", {})
    ocr = jload(f"{CACHE}/an_ocr.json", {})
    zs = jload(f"{CACHE}/an_zeroshot.json", {"probs": {}})["probs"]
    out = {}
    for q, t in pl.items():
        tokens = name_tokens(taxa[q])
        for role in ("video", "image", "sound"):
            for title in t[role]:
                f = files[title]
                key = f"{role}:{f['sha1']}"
                reject, review, audio = [], [], None
                if not os.path.exists(raw_path(f, role)):
                    reject.append("not downloaded")
                elif not tr.get(key, {}).get("ok"):
                    reject.append("transcoding failed")
                elif not dec.get(key, {}).get("ok"):
                    reject.append("does not decode")
                if role in ("video", "image") and key in ocr:
                    boxes = ocr[key]
                    texts = [
                        r["t"].strip()
                        for r in boxes
                        if r["c"] >= 0.3 and len(norm(r["t"])) >= 3
                    ]
                    if names_in(texts, tokens):
                        reject.append("species name burned into the picture (OCR)")
                    elif texts:
                        review.append("text in picture")
                    elif any(  # stylised or low-contrast captions
                        r["c"] < 0.3
                        and r["box"][2] - r["box"][0] >= 120
                        and r["box"][3] - r["box"][1] >= 18
                        and len(r["t"].strip()) >= 6
                        for r in boxes
                    ):
                        review.append(
                            "text in picture: large text region the OCR could not read"
                        )
                if role in ("video", "image") and key in zs:
                    m = np.mean(np.array(zs[key]), 0)
                    probs = {
                        BAD_TYPES[i]: round(float(m[i]), 2)
                        for i in BAD_TYPES
                        if m[i] >= 0.15
                    }
                    if probs:
                        review.append("media type: " + max(probs, key=probs.get))
                akey = (
                    f"audio:{f['sha1']}"
                    if role == "video"
                    else key
                    if role == "sound"
                    else None
                )
                if akey in au:
                    a = au[akey]
                    audio = audio_class(a)
                    text = asr.get(akey, {}).get("text", "")[:200]
                    if text and names_in([text], tokens):
                        review.append("transcript contains the species name")
                    speech, music = a["ast_sel"]["Speech"][1], a["ast_sel"]["Music"][1]
                    if audio.startswith("natural") and (
                        speech >= 0.2 or a["vad_sec"] >= 0.5 or music >= 0.2
                    ):
                        review.append("borderline speech/music")
                elif role == "video":
                    audio = "no audio track"
                out[key] = {
                    "reject": reject,
                    "review": review,
                    "audio": audio,
                    "title": title,
                }
    return out


def duplicate_pairs():
    """Near-duplicate candidates from DINOv2 embeddings: photo vs video frames, photo vs photo, video vs video."""
    import numpy as np

    z = np.load(f"{CACHE}/an_embed.npz")
    keys = [str(k) for k in z["keys"]]
    emb = z["dino"].astype("float32")
    owner = np.array([":".join(k.split(":")[:2]) for k in keys])
    sim = emb @ emb.T
    pairs = {}
    for i, j in zip(*np.where(np.triu(sim, 1) >= DUP_FLAG)):
        a, b = owner[i], owner[j]
        if a != b and (sim[i, j] >= 0.85 or a[:5] != b[:5]):
            k = tuple(sorted((a, b)))
            pairs[k] = max(pairs.get(k, 0), float(sim[i, j]))
    return sorted(([round(v, 3), a, b] for (a, b), v in pairs.items()), reverse=True)


def attribution_author(f, title, overrides):
    """Author as the file page gives it, cleaned for the attribution table."""
    if title in overrides:
        return overrides[title]
    a = author_of(f)
    if a.startswith("This file has been provided by the British Library"):
        return (
            'British Library (credit line on the file page: "This file has been provided by the British Library '
            'from its digital collections"; the file page names no recordist)'
        )
    a = re.sub(
        r"\s*\.mw-parser-output.*$", "", a, flags=re.S
    )  # CSS of a template leaked into the text
    a = re.sub(r"\s*\]\]\s*$", "", re.sub(r"\s+", " ", a)).strip()
    h = len(a) // 2
    if (
        len(a) > 3 and a[:h].strip() == a[h:].strip()
    ):  # visible and hidden copy of the same text
        a = a[:h].strip()
    if a.startswith("uploader: "):
        a = a[len("uploader: ") :] + " (uploader; the file page names no other author)"
    if not a or re.fullmatch(r"\[\d+\]", a):
        a = (
            f.get("uploader") or "unknown"
        ) + " (uploader; the file page names no other author)"
    return a


def ymd(s):
    s = (s or "").strip()
    m = re.search(r"\b(1[89]\d\d|20\d\d)[-:/.](\d\d)[-:/.](\d\d)\b", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"\b(\d{1,2})[./](\d{1,2})[./](1[89]\d\d|20\d\d)\b", s)
    if m:
        d, mo = int(m.group(1)), int(m.group(2))
        d, mo = (d, mo) if mo <= 12 else (mo, d)
        return f"{m.group(3)}-{mo:02d}-{d:02d}"
    m = re.search(r"\b(1[89]\d\d|20\d\d)-(0[1-9]|1[0-2])\b", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-01"
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", s)
    return f"{m.group(1)}-01-01" if m else None


def created_date(f):
    """The earliest of the file page's date and the EXIF date that is not after the upload, else the upload date."""
    up = f["uploaded"][:10]
    dates = [
        d
        for d in (ymd(f.get("date")), ymd(f.get("exif_date")))
        if d and "1900" <= d <= up
    ]
    return min(dates) if dates else up


def modifications(role, f, tr, kind):
    """What was changed relative to the Commons file."""
    if role == "image":
        size = f"{f.get('width')}x{f.get('height')} px original"
        src = (
            f"the {kind[5:]} px wide Commons thumbnail of the {size}"
            if kind.startswith("thumb")
            else f"the {size}"
        )
        return (
            f"photo: {src}, downscaled to at most 1024 px on the long side where larger and re-encoded as JPEG; "
            "not cropped or otherwise edited"
        )
    rec = tr.get(f"{role}:{f['sha1']}", {})
    src_dur, start, dur = rec.get("src_dur") or 0, rec.get("start"), rec.get("dur") or 0
    if start is None:
        span = f"the first {dur:.1f} s"
    elif src_dur <= CLIP + 0.05:
        span = f"the whole {src_dur:.1f} s"
    else:
        span = f"{start:.1f}-{start + dur:.1f} s of the {src_dur:.1f} s original"
    src = (
        "the Commons 480p transcode" if kind == "transcode480p" else "the original file"
    )
    return (
        f"video: {span}, taken from {src}; scaled to 360 px height at 15 fps and re-encoded as H.264 without sound; "
        "the soundtrack of the same span downmixed to mono and resampled to 16 kHz (16-bit WAV, used where the task "
        "has an audio column)"
    )


def stage_export():
    from datasets import Audio, Dataset, Features, Image, Value, Video

    files = jload(f"{CACHE}/files.json")
    taxa = jload(f"{SRC}/taxa.json")
    tr = jload(f"{CACHE}/transcode.json", {})
    dlog = jload(f"{CACHE}/download_log.json", {})
    authors = jload(f"{HERE}/attribution_overrides.json")["authors"]
    with open(f"{HERE}/decisions.csv", newline="") as fh:
        decisions = {r["key"]: r for r in csv.DictReader(fh)}
    pl, drops = plan()
    flags = content_flags(pl, files)
    key_of = lambda role, title: f"{role}:{files[title]['sha1']}"  # noqa: E731

    # 1. per-file content checks and review decisions
    usable, natural_audio = {}, {}
    for t in pl.values():
        for role in ("video", "image", "sound"):
            for x in t[role]:
                k = key_of(role, x)
                fl, d = flags[k], decisions.get(k)
                pending = [
                    r
                    for r in fl["review"]
                    if not r.startswith(("borderline", "transcript"))
                ]
                if fl["reject"]:
                    why = fl["reject"][0]
                elif d and d["decision"] == "remove":
                    why = "manual review: " + d["reason"]
                elif pending and not d:
                    why = "flagged (%s) and not reviewed" % pending[0].split(":")[0]
                else:
                    why = None
                usable[k] = why is None
                if why:
                    drops[f"{role}: {why}"] += 1
                    continue
                if role in ("video", "sound"):
                    # soundtracks with speech or music are not used; borderline cases only after a keep decision
                    ad = decisions.get("audio:" + k)
                    if ad:
                        natural = ad["decision"] == "keep"
                    else:
                        doubtful = {
                            "borderline speech/music",
                            "transcript contains the species name",
                        }
                        audio = fl["audio"] or "no audio track"
                        natural = audio.startswith("natural") and not doubtful & set(
                            fl["review"]
                        )
                    natural_audio[k] = natural
                    if role == "sound" and not natural:
                        usable[k] = False

    # 2. near-duplicates: reviewed pairs, and unreviewed pairs above DUP_AUTO
    for sim, a, b in duplicate_pairs():
        d = decisions.get(f"dup:{a}|{b}")
        if (
            not (usable.get(a) and usable.get(b))
            or (d and d["decision"] == "keep")
            or (not d and sim < DUP_AUTO)
        ):
            continue
        victim = a if a.startswith("image") else b  # a photo goes before a video
        usable[victim] = False
        drops[victim.split(":")[0] + ": near-duplicate of another item"] += 1

    # 3. tasks
    videos = {
        q: [v for v in t["video"] if usable.get(key_of("video", v))]
        for q, t in pl.items()
    }
    photos = {
        q: [p for p in t["image"] if usable.get(key_of("image", p))]
        for q, t in pl.items()
    }
    av = {
        q: [v for v in vs if natural_audio.get(key_of("video", v))]
        for q, vs in videos.items()
    }
    vid = lambda v: "v_" + files[v]["sha1"][:12]  # noqa: E731
    pid = lambda p: "i_" + files[p]["sha1"][:12]  # noqa: E731

    def video_item(v):
        sha = files[v]["sha1"]
        return vid(v), {
            "video": f"{MEDIA}/video/{sha}.mp4",
            "audio": f"{MEDIA}/audio/{sha}.wav",
        }

    def photo_item(p):
        return pid(p), {"image": f"{MEDIA}/image/{files[p]['sha1']}.jpg"}

    paired = sorted(q for q in pl if av[q] and photos[q])
    # the video corpus also holds videos of species without a usable photo, as distractors
    video_corpus = sorted({v for q in pl for v in av[q]}, key=vid)
    photo_corpus = sorted({p for q in pl for p in photos[q]}, key=pid)
    tasks = {
        "CommonsSpeciesI2VARetrieval": dict(
            queries=[photo_item(p) for q in paired for p in photos[q]],
            corpus=[video_item(v) for v in video_corpus],
            qrels=[(pid(p), vid(v)) for q in paired for p in photos[q] for v in av[q]],
        ),
        "CommonsSpeciesVA2IRetrieval": dict(
            queries=[video_item(v) for q in paired for v in av[q]],
            corpus=[photo_item(p) for p in photo_corpus],
            qrels=[(vid(v), pid(p)) for q in paired for v in av[q] for p in photos[q]],
        ),
    }

    # 4. attribution and metadata of every item
    meta = {}
    for q in pl:
        lineage = taxa[q]["lineage"]
        for kind, ids, items in (("video", vid, videos[q]), ("photo", pid, photos[q])):
            for x in items:
                f = files[x]
                source = dlog.get(x, {}).get("kind", "original")
                meta[ids(x)] = {
                    "id": ids(x),
                    "kind": kind,
                    "taxon": q,
                    "scientific_name": taxa[q]["name"],
                    **{
                        r: lineage.get(r) or ""
                        for r in ("genus", "family", "order", "class")
                    },
                    "file_page": f["page"],
                    "author": attribution_author(f, x, authors),
                    "uploader": f["uploader"] or "",
                    "license": "Public domain"
                    if f["license"].lower() == "public domain"
                    else f["license"],
                    "license_url": f["license_url"] or "",
                    "source_file": source,
                    "sha1": f["sha1"],
                    "created": created_date(f),
                    "uploaded": f["uploaded"][:10],
                    "modifications": modifications(
                        "image" if kind == "photo" else kind, f, tr, source
                    ),
                }

    feature = {"image": Image(), "video": Video(), "audio": Audio(sampling_rate=16000)}
    for name, t in tasks.items():
        root = f"{W}/dataset/{name}"
        shutil.rmtree(root, ignore_errors=True)
        for part in ("queries", "corpus"):
            rows = t[part]
            cols = list(rows[0][1])
            os.makedirs(f"{root}/{part}")
            per = (
                40 if "video" in cols else 100
            )  # small shards keep Arrow offsets under 2 GB
            n = (len(rows) + per - 1) // per
            features = Features(
                {"id": Value("string"), **{c: feature[c] for c in cols}}
            )
            for s in range(n):
                chunk = rows[s * per : (s + 1) * per]
                data = {"id": [i for i, _ in chunk]}
                for c in cols:
                    data[c] = [
                        {
                            "bytes": open(m[c], "rb").read(),
                            "path": i + os.path.splitext(m[c])[1],
                        }
                        for i, m in chunk
                    ]
                Dataset.from_dict(data, features=features).to_parquet(
                    f"{root}/{part}/test-{s:05d}-of-{n:05d}.parquet"
                )
        os.makedirs(f"{root}/qrels")
        qrels = {
            "query-id": [a for a, _ in t["qrels"]],
            "corpus-id": [b for _, b in t["qrels"]],
            "score": [1] * len(t["qrels"]),
        }
        features = Features(
            {
                "query-id": Value("string"),
                "corpus-id": Value("string"),
                "score": Value("int64"),
            }
        )
        Dataset.from_dict(qrels, features=features).to_parquet(
            f"{root}/qrels/test-00000-of-00001.parquet"
        )
        rows = [meta[i] for i, _ in t["queries"] + t["corpus"]]
        os.makedirs(f"{root}/metadata")
        Dataset.from_dict({k: [r[k] for r in rows] for k in rows[0]}).to_parquet(
            f"{root}/metadata/test-00000-of-00001.parquet"
        )
        with open(f"{root}/attribution.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(
            name,
            len(t["queries"]),
            "queries",
            len(t["corpus"]),
            "documents",
            len(t["qrels"]),
            "qrels",
        )
    for k, v in sorted(drops.items()):
        print(f"{v:5d}  {k}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage", choices=["source", "meta", "select", "download", "transcode", "export"]
    )
    ap.add_argument("--work-dir", default="work")
    args = ap.parse_args()
    W = os.path.abspath(args.work_dir)
    SRC, CACHE, RAW, MEDIA = f"{W}/src", f"{W}/cache", f"{W}/raw", f"{W}/media"
    for d in (SRC, CACHE):
        os.makedirs(d, exist_ok=True)
    globals()["stage_" + args.stage]()
