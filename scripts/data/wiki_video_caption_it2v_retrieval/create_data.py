"""Build WikiVideoCaptionIT2VRetrieval from English Wikipedia and Wikimedia Commons.

Query: the lead photo of an English Wikipedia article + the caption editors wrote for
a Commons video embedded in that article. Corpus: the embedded videos, without audio.

    python create_data.py WORK_DIR [STEP ...]

Steps (all by default, in this order): articles wikitext parse fileinfo select
download encode framematch freeze finalize strip write. API responses are cached in
WORK_DIR/cache so the network steps can be resumed. The network steps read the
current Wikipedia and Commons pages, so a fresh run will not give exactly the
published data; the data on the Hugging Face Hub is the frozen version (API
responses of December 2026).

Photos and videos that the filters missed were found by Claude Opus 5.5 (Anthropic),
a vision-language model, looking at contact sheets sorted by SigLIP "not a photo" /
"not camera footage" scores and DINOv2 photo-to-frame similarity. Its decisions
(44 videos, 42 photos, 57 queries dropped) and authors read from Commons file pages
are listed in decisions.json. No person reviewed them.

Needs mwparserfromhell, opencv-python-headless, numpy, pyarrow and ffmpeg/ffprobe.
"""

from __future__ import annotations

import collections
import csv
import difflib
import hashlib
import html
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from multiprocessing import Pool

import mwparserfromhell as mwp

HERE = os.path.dirname(os.path.abspath(__file__))
DECISIONS = json.load(open(f"{HERE}/decisions.json"))
UA = "WikiVideoCaptionIT2V-builder/1.0 (https://github.com/embeddings-benchmark/mteb)"
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE = (
    os.path.join(os.path.dirname(FFMPEG), "ffprobe") if "/" in FFMPEG else "ffprobe"
)
VIDEO_EXT = (".webm", ".ogv", ".mpg", ".mpeg", ".ogg", ".mp4")
W = ""  # work directory, set in __main__


def key(name):
    return hashlib.sha1(name.encode()).hexdigest()[:16]


def photo_of(row):
    return row["pageimage"].replace("_", " ")


def qkey(row):
    return f"{row['pageid']}|{row['file']}"


def load(name):
    return json.load(open(f"{W}/{name}"))


def save(obj, name):
    json.dump(obj, open(f"{W}/{name}", "w"))


def plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def fetch(url, out):
    """Download url to out, retrying on rate limits. Returns False on other errors."""
    for attempt in range(6):
        time.sleep(0.5)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=900) as r:
                data = r.read()
            open(out, "wb").write(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503):
                return False
        except OSError:
            pass
        time.sleep(60 * (attempt + 1))
    return False


def api(host, params):
    """Cached GET on the MediaWiki API, slow enough to stay under its rate limit."""
    params = {**params, "format": "json", "formatversion": "2"}
    h = hashlib.sha1((host + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    path = f"{W}/cache/api/{h[:2]}/{h}.json"
    if not os.path.exists(path):
        url = f"https://{host}/w/api.php?" + urllib.parse.urlencode(params)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        while True:
            time.sleep(6)
            if not fetch(url, path):
                raise RuntimeError(f"request failed: {url}")
            if json.load(open(path)).get("error", {}).get("code") != "ratelimited":
                break
            time.sleep(120)
    return json.load(open(path))


def batches(files, n=50, maxlen=6000):
    """Split file names into API batches of at most n titles and maxlen URL chars."""
    out, cur = [], []
    for f in files:
        titles = "|".join("File:" + x for x in cur + [f])
        if cur and (len(cur) >= n or len(urllib.parse.quote(titles)) > maxlen):
            out.append(cur)
            cur = []
        cur.append(f)
    return out + ([cur] if cur else [])


# ---------------------------------------------------------------- articles, wikitext
def step_articles():
    titles = {}
    for ext in ["webm", "ogv"]:
        for sort in ["create_timestamp_asc", "create_timestamp_desc"]:
            offset = 0
            while offset is not None and offset < 10000:
                d = api(
                    "en.wikipedia.org",
                    {
                        "action": "query",
                        "list": "search",
                        "srsearch": f'insource:"{ext}"',
                        "srnamespace": 0,
                        "srlimit": 500,
                        "sroffset": offset,
                        "srsort": sort,
                        "srprop": "",
                    },
                )
                for x in d["query"]["search"]:
                    titles[x["pageid"]] = x["title"]
                offset = d.get("continue", {}).get("sroffset")
    save(titles, "articles.json")
    print(len(titles), "articles")


def step_wikitext():
    ids = sorted(int(k) for k in load("articles.json"))
    out = {}
    for i in range(0, len(ids), 50):
        d = api(
            "en.wikipedia.org",
            {
                "action": "query",
                "pageids": "|".join(map(str, ids[i : i + 50])),
                "prop": "revisions|pageimages",
                "rvprop": "content|ids",
                "rvslots": "main",
                "piprop": "name",
            },
        )
        for p in d["query"]["pages"]:
            if "revisions" in p:
                rev = p["revisions"][0]
                out[p["pageid"]] = {
                    "title": p["title"],
                    "revid": rev["revid"],
                    "pageimage": p.get("pageimage"),
                    "text": rev["slots"]["main"]["content"],
                }
    save(out, "wikitext.json")
    print(len(out), "pages")


# ---------------------------------------------------------------- video embeds and captions
IMAGE_OPTION = re.compile(
    r"^(thumb|thumbnail|frame|framed|frameless|left|right|center|centre|none|"
    r"upright(=.*|\s+[\d.]+)?|border|baseline|middle|top|text-top|bottom|text-bottom|"
    r"sub|super|loop|muted|\d*x?\d+\s*px|(alt|link|start|end|thumbtime|poster|page|"
    r"class|lang|upright|disablecontrols)\s*=.*)$",
    re.I,
)
# templates rendered as their first positional argument
KEEP_ARG = set(
    "nowrap|nobr|small|smaller|big|em|i|b|strong|sic|angbr|abbr|lang|transl|nihongo|"
    "nihongo2|korean|keep together|noitalic|not a typo|ill|interlanguage link|"
    "proper name|visible anchor|vanchor|anchor+|highlight|smallcaps|sc|ipa|math|mvar|"
    "var|linktext|lit|literally".split("|")
)
# templates rendered as nothing; any other template makes the caption unusable
DROP = set(
    "efn|efn-ua|refn|sfn|sfnp|harvnb|cn|citation needed|clarify|flagicon|flag icon|!|"
    "dash|spaced ndash|snd|spnd|-|clear|break|br|ref|r|rp|dubious|when|who|which|"
    "by whom|according to whom|update after|as of".split("|")
)


def split_top(s):
    """Split on '|' outside [[...]] and {{...}}."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        two = s[i : i + 2]
        if two in ("[[", "{{", "]]", "}}"):
            depth += 1 if two in ("[[", "{{") else -1
            cur.append(two)
            i += 2
            continue
        if s[i] == "|" and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(s[i])
        i += 1
    out.append("".join(cur))
    return out


def render_templates(code, unknown):
    for t in code.filter_templates(recursive=False):
        name = str(t.name).strip().lower().replace("_", " ")
        pos = [str(p.value).strip() for p in t.params if not p.showkey]
        if name in ("convert", "cvt"):
            out = []
            for p in pos:
                out.append(p)
                connectors = ("to", "and", "or", "by", "x", "-", "+/-")
                if re.search(r"[a-zA-Z]", p) and p.lower() not in connectors:
                    break
            rep = " ".join(out).replace(" - ", "–")
        elif name in ("circa", "c.", "c"):
            rep = "c. " + (pos[0] if pos else "")
        elif name in ("lang", "transl", "transliteration") and len(pos) >= 2:
            rep = pos[1]
        elif name.startswith("lang-") and pos:
            rep = pos[0]
        elif name in ("dash", "spaced ndash", "snd", "spnd", "ndash", "–"):
            rep = " – "
        elif name in DROP or name.startswith(("cite", "citation", "refn")):
            rep = ""
        elif name in KEEP_ARG and pos:
            rep = pos[0]
        else:
            rep = ""
            unknown.append(name)
        try:
            code.replace(t, render_templates(mwp.parse(rep), unknown) if rep else rep)
        except ValueError:
            pass
    return str(code)


def clean_caption(s, unknown):
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = render_templates(mwp.parse(s), unknown)
    t = mwp.parse(s).strip_code(normalize=True, collapse=True)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t)).strip()


def norm_file(f):
    f = re.sub(r"^(File|Image|Media)\s*:", "", f.strip(), flags=re.I)
    f = f.strip().replace("_", " ")
    return f[:1].upper() + f[1:]


def last_caption_part(parts):
    cap = ""
    for p in parts:
        if p.strip() and not IMAGE_OPTION.match(p.strip()):
            cap = p
    return cap.strip()


def extract_embeds(text):
    """Video files embedded in an article, from [[File:...]], <gallery> and templates."""
    res = []
    code = mwp.parse(text)
    for wl in code.filter_wikilinks(recursive=True):
        title = str(wl.title).strip()
        if re.match(r"^(File|Image)\s*:", title, re.I) and norm_file(
            title
        ).lower().endswith(VIDEO_EXT):
            parts = split_top(str(wl.text)) if wl.text is not None else []
            cap = last_caption_part(parts)
            res.append({"file": norm_file(title), "caption_raw": cap, "ctx": "link"})
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).strip().lower() != "gallery" or tag.contents is None:
            continue
        for line in str(tag.contents).split("\n"):
            parts = split_top(line.strip())
            f = norm_file(parts[0]) if parts else ""
            if f.lower().endswith(VIDEO_EXT):
                cap = last_caption_part(parts[1:])
                res.append({"file": f, "caption_raw": cap, "ctx": "gallery"})
    for tpl in code.filter_templates(recursive=True):
        params = {str(p.name).strip().lower(): str(p.value).strip() for p in tpl.params}
        for k, v in params.items():
            f = norm_file(v.split("\n")[0])
            if not f.lower().endswith(VIDEO_EXT) or "|" in f or "[[" in v:
                continue
            m = re.match(r"^([a-z_ ]*?)(\d*)$", k)
            base, num = (m.group(1), m.group(2)) if m else (k, "")
            caption_keys = [
                f"caption{num}",
                f"{base}_caption{num}",
                f"{base} caption{num}",
                f"{base}caption{num}",
                f"footer{num}" if num else "caption",
                f"alt{num}",
            ]
            cap = next((params[c] for c in caption_keys if params.get(c)), "")
            media_keys = ("video", "image", "photo", "media", "file", "picture", "img")
            if base in media_keys or k.startswith(("image", "video")) or num:
                ctx = f"tpl:{str(tpl.name).strip()[:40]}:{k}"
                res.append({"file": f, "caption_raw": cap, "ctx": ctx})
    for r in res:
        r["dropped_templates"] = []
        cap = r["caption_raw"]
        r["caption"] = clean_caption(cap, r["dropped_templates"]) if cap else ""
    return res


def step_parse():
    pages = list(load("wikitext.json").items())
    with Pool(16) as pool:
        embeds = pool.map(extract_embeds, [p["text"] for _, p in pages], chunksize=20)
    rows = []
    for (pid, p), ex in zip(pages, embeds):
        seen = set()
        for r in ex:
            if (r["file"], r["caption"]) not in seen:
                seen.add((r["file"], r["caption"]))
                info = {k: p[k] for k in ("title", "revid", "pageimage")}
                rows.append({"pageid": int(pid), **info, **r})
    save(rows, "embeds.json")
    print(len(rows), "embeds,", sum(bool(r["caption"]) for r in rows), "with a caption")


# ---------------------------------------------------------------- Commons file info
STOP = set("the of and in a an on at to for by with from de la le is as its".split())


def title_tokens(s):
    words = re.findall(r"[a-z0-9]+", s.lower())
    return {w for w in words if w not in STOP and len(w) > 2}


def fetch_fileinfo(files):
    info = {}
    for batch in batches(files):
        d = api(
            "commons.wikimedia.org",
            {
                "action": "query",
                "titles": "|".join("File:" + f for f in batch),
                "prop": "imageinfo|categories",
                "iiprop": "url|size|mime|mediatype|extmetadata|sha1|timestamp|user",
                "iiextmetadatalanguage": "en",
                "cllimit": "max",
                "clshow": "!hidden",
            },
        )
        norm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
        for p in d["query"]["pages"]:
            name = norm.get(p["title"], p["title"])[5:]
            if p.get("missing") or "imageinfo" not in p:
                info[name] = None
                continue
            ii = p["imageinfo"][0]
            em = {k: v.get("value") for k, v in ii.get("extmetadata", {}).items()}
            info[name] = {
                "pageid": p.get("pageid"),
                "url": ii.get("url"),
                "descurl": ii.get("descriptionurl"),
                "size": ii.get("size"),
                "width": ii.get("width"),
                "height": ii.get("height"),
                "duration": ii.get("duration"),
                "mime": ii.get("mime"),
                "mediatype": ii.get("mediatype"),
                "sha1": ii.get("sha1"),
                "uploader": ii.get("user"),
                "timestamp": ii.get("timestamp"),
                "license": em.get("LicenseShortName"),
                "license_url": em.get("LicenseUrl"),
                "all_categories": em.get("Categories"),
                "artist": em.get("Artist"),
                "credit": em.get("Credit"),
                "description": em.get("ImageDescription"),
                "date": em.get("DateTimeOriginal") or em.get("DateTime"),
                "categories": [c["title"][9:] for c in p.get("categories", [])],
            }
    return info


def priority(e):
    """Caption repeats no article-title word, not .ogg, at most 40 words."""
    return (
        not e["title_token_in_caption"]
        and not e["file"].lower().endswith(".ogg")
        and len(e["caption"].split()) <= 40
    )


def step_fileinfo():
    audio_ctx = re.compile(r"spoken|listen|audio|pronunciation|sound", re.I)
    cand = []
    for e in load("embeds.json"):
        if (
            len(e["caption"].split()) >= 2
            and (e["pageimage"] or "").lower().endswith((".jpg", ".jpeg"))
            and not audio_ctx.search(e["ctx"])
            and "videowiki" not in e["file"].lower()
        ):
            title = title_tokens(e["title"].split("(")[0])
            e["title_token_in_caption"] = bool(title & title_tokens(e["caption"]))
            cand.append(e)
    pri = [e for e in cand if priority(e)]
    videos = fetch_fileinfo(sorted({e["file"] for e in pri}))

    def usable(v):
        return v and v["mediatype"] == "VIDEO" and 3 <= (v.get("duration") or 0) <= 180

    images = fetch_fileinfo(
        sorted({photo_of(e) for e in pri if usable(videos.get(e["file"]))})
    )
    save(videos, "videoinfo.json")
    save(images, "imageinfo.json")
    save(cand, "candidates.json")
    print(len(cand), "candidates")


# ---------------------------------------------------------------- select
OPEN_LICENCE = re.compile(
    r"^(cc0|public domain|pdm-owner|cc by(-sa)? \d(\.\d)?( [a-z]+)?|fal|attribution|"
    r"copyrighted free use)$",
    re.I,
)
SYNTHETIC = re.compile(
    r"animat|simulat|visuali[sz]|render|\bcgi\b|computer[- ]generated|3d model|"
    r"screencast|screen ?record|gameplay|video ?game|slide ?show|infographic|diagram|"
    r"\bmap\b|maps\b|explainer|videowiki|spoken wikipedia|text[- ]to[- ]speech|\btts\b|"
    r"ai[- ]generated|generated by|sora\b|veo\b|midjourney|stable diffusion|synthes|"
    r"lecture|presentation|tutorial|karaoke|lyric|subtitle|motion graphic|cartoon|"
    r"stop[- ]motion|claymation|title card|logo|intro\b|"
    r"zoom(s|ing)? (in|into|out|on|through)|pan(s|ning)? (across|over)|hubblecast|"
    r"esa/hubble|eso ?\d{3,4}|artist.s (impression|concept)",
    re.I,
)
ASTRONOMY = re.compile(
    r"videos of astronomy|satellite pictures|unidentified astronomy|"
    r"astronomical (animation|simulation)|"
    r"videos of (galaxies|nebulae|exoplanets|black holes)",
    re.I,
)
NOT_PHOTO = re.compile(
    r"montage|collage|composite image|poster|album cover|book cover|cover art|logo|"
    r"screenshot|title card|\bmap\b|diagram|painting|drawing|illustration|engraving|"
    r"lithograph|woodcut|scan of|frame from|still from|film still|video still",
    re.I,
)
TRAILER = re.compile(
    r"trailer|full film|full movie|feature film|film excerpt|film clip|movie clip", re.I
)
FLAGGED = re.compile(
    r"deletion request|copyright violation|possibly unfree|no permission|no source",
    re.I,
)
CAPTION_STOP = set(
    "the of and in a an on at to for by with from de la le is as its this that his "
    "her their its are was were be has had near during after before into over "
    "under".split()
)
GENERIC = set(
    "video videos clip clips footage film films part parts recording recordings short "
    "shown showing shows view views example examples taken filmed recorded seen see "
    "one two three first second scene scenes movie version".split()
)
DOMAINS = {
    "organism": r"\{\{\s*(speciesbox|taxobox|automatic taxobox|subspeciesbox|"
    r"infraspeciesbox|virusbox|hybridbox)",
    "person": r"\{\{\s*infobox (person|officeholder|scientist|musical artist|"
    r"sportsperson|football biography|military person|writer|artist|politician|"
    r"royalty|religious biography|tennis|cricketer|baseball biography|"
    r"basketball biography|ice hockey player|boxer|martial artist|chess|actor|comedian|"
    r"dancer|model|youtuber|astronaut)|\[\[category:\d{3,4} births",
    "vehicle/machine": r"\{\{\s*infobox (aircraft|locomotive|ship|weapon|automobile|"
    r"rocket|spacecraft|train|tram|vehicle|military vehicle|bus|motorcycle|gun|"
    r"launch vehicle|engine|machine|computer|device|tool|instrument)",
    "event": r"\{\{\s*infobox (event|military conflict|civil conflict|election|protest|"
    r"disaster|earthquake|storm|hurricane|weather event|airliner accident|"
    r"aircraft occurrence|rail accident|terrorist attack|sport event|sports event|"
    r"competition|festival|recurring event|historical event|news event|attack|"
    r"military operation|riot|wildfire|flood|eruption|eclipse|spaceflight|mission)",
    "place/structure": r"\{\{\s*infobox (settlement|building|bridge|station|uk place|"
    r"french commune|german location|italian comune|castle|church|mosque|temple|"
    r"stadium|venue|museum|park|protected area|mountain|river|lake|island|"
    r"body of water|waterfall|glacier|volcano|cave|street|road|dam|historic site|nrhp|"
    r"military installation|airport|zoo|university|school|hospital|religious building|"
    r"lighthouse|tower|skyscraper|cemetery|monument|square|canal|port|mine|"
    r"power station|landform|valley|beach|forest|desert|country|province|state|"
    r"district|city|town|village|neighborhood|rail line|subway|metro|amusement park|"
    r"attraction|shopping mall|hotel|garden)",
}


def caption_words(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in CAPTION_STOP]


def stem(w):
    if w.endswith("es") and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and len(w) > 4:
        return w[:-1]
    return w


def title_leak(title, caption):
    """True if a caption word is a variant (plural, prefix, small edit) of a title word."""

    def words(s):
        return [stem(w) for w in caption_words(s) if len(w) >= 3 and not w.isdigit()]

    for c in words(caption):
        for t in words(title.split(" (")[0]):
            n = min(len(c), len(t))
            if c == t or (
                n >= 5
                and (c.startswith(t) or t.startswith(c) or (len(t) >= 6 and t in c))
            ):
                return True
            if (
                n >= 6
                and abs(len(c) - len(t)) <= 2
                and difflib.SequenceMatcher(None, c, t).ratio() >= 0.85
            ):
                return True
    return False


def reject_reason(e, v, im):
    if v is None:
        return "video missing"
    if v["mediatype"] != "VIDEO":
        return "not a video"
    if not 3 <= (v.get("duration") or 0) <= 180:
        return "duration outside 3-180 s"
    if im is None:
        return "page image not on Commons"
    if im["mediatype"] != "BITMAP" or im["mime"] != "image/jpeg":
        return "page image not jpeg"
    if min(v["width"] or 0, v["height"] or 0) < 240:
        return "video short side < 240"
    if min(im["width"] or 0, im["height"] or 0) < 300:
        return "image short side < 300"
    if not OPEN_LICENCE.search(plain(v["license"])):
        return "video licence"
    if not OPEN_LICENCE.search(plain(im["license"])):
        return "image licence"
    v_cats, im_cats = v.get("all_categories") or "", im.get("all_categories") or ""
    if FLAGGED.search(v_cats) or FLAGGED.search(im_cats):
        return "deletion/copyright flag"
    if ASTRONOMY.search(v_cats):
        return "astronomy video"
    v_meta = " ".join(
        [e["file"], plain(v["description"]), " ".join(v["categories"]), v_cats]
    )
    im_meta = " ".join(
        [e["pageimage"], plain(im["description"]), " ".join(im["categories"]), im_cats]
    )
    if SYNTHETIC.search(v_meta):
        return "synthetic video keyword"
    if SYNTHETIC.search(e["caption"]):
        return "synthetic keyword in caption"
    if e["dropped_templates"]:
        return "unrendered template in caption"
    if NOT_PHOTO.search(im_meta):
        return "page image not a photo"
    if TRAILER.search(v_meta + " " + e["caption"]):
        return "film trailer or excerpt"
    if len(e["caption"].split()) > 40:
        return "caption > 40 words"
    if e["file"] == photo_of(e) or v["sha1"] == im["sha1"]:
        return "page image is the video"
    if title_leak(e["title"], e["caption"]):
        return "caption repeats an article-title word"
    content = [
        w
        for w in caption_words(e["caption"])
        if w not in GENERIC and not w.isdigit() and len(w) > 1
    ]
    if not content:
        return "caption has no content word"
    return None


def step_select():
    videos, images = load("videoinfo.json"), load("imageinfo.json")
    counts, pool = collections.Counter(), []
    for e in filter(priority, load("candidates.json")):
        v, im = videos.get(e["file"]), images.get(photo_of(e))
        why = reject_reason(e, v, im)
        counts[why or "kept"] += 1
        if why is None:
            pool.append(
                {
                    **e,
                    "duration": v.get("duration") or 0,
                    "video_license": plain(v["license"]),
                    "image_license": plain(im["license"]),
                    "video_uploader": v["uploader"],
                    "image_uploader": im["uploader"],
                }
            )
    save(pool, "pool.json")
    wikitext = load("wikitext.json")
    domains = {}
    for p in pool:
        text = wikitext[str(p["pageid"])]["text"].lower()
        domains[str(p["pageid"])] = next(
            (name for name, rx in DOMAINS.items() if re.search(rx, text)),
            "other",
        )
    save(domains, "domains.json")
    for k, n in counts.most_common():
        print(f"{n:6d}  {k}")


# ---------------------------------------------------------------- download, encode
def step_download():
    """Photos: largest Commons thumbnail up to 960 px wide. Videos: the Commons WebM
    transcodes (the originals are heavily rate-limited for scripts)."""
    pool = load("pool.json")
    videos, images = load("videoinfo.json"), load("imageinfo.json")
    for d in ("raw", "image", "video"):
        os.makedirs(f"{W}/media/{d}", exist_ok=True)
    thumb = "https://upload.wikimedia.org/wikipedia/commons/thumb"
    for name in sorted({photo_of(r) for r in pool}):
        out = f"{W}/media/image/{key(name)}.jpg"
        if os.path.exists(out):
            continue
        info = images[name]
        width = next(s for s in (960, 500, 330, 250) if s < info["width"] or s == 250)
        a, b, f = urllib.parse.urlparse(info["url"]).path.split("/")[-3:]
        fetch(f"{thumb}/{a}/{b}/{f}/{width}px-{f}", out)
    transcoded = "https://upload.wikimedia.org/wikipedia/commons/transcoded"
    for name in sorted({r["file"] for r in pool}):
        raw = f"{W}/media/raw/{key(name)}"
        if os.path.exists(f"{W}/media/video/{key(name)}.mp4"):
            continue
        a, b, f = urllib.parse.urlparse(videos[name]["url"]).path.split("/")[-3:]
        for suffix in ("480p.vp9", "360p.vp9", "480p", "360p", "240p.vp9", "240p"):
            if fetch(f"{transcoded}/{a}/{b}/{f}/{f}.{suffix}.webm", raw):
                break


def encode(raw):
    """No audio, short side <= 480 px, <= 30 fps, H.264."""
    out = f"{W}/media/video/{os.path.basename(raw)}.mp4"
    scale = (
        "scale='if(lt(iw,ih),trunc(min(480,iw)/2)*2,-2)'"
        ":'if(lt(iw,ih),-2,trunc(min(480,ih)/2)*2)',format=yuv420p"
    )
    r = run(
        *[FFMPEG, "-y", "-v", "error", "-threads", "2", "-i", raw, "-an", "-sn", "-dn"],
        *["-vf", scale, "-fpsmax", "30", "-c:v", "libx264", "-preset", "veryfast"],
        *["-crf", "28", "-movflags", "+faststart", out + ".tmp.mp4"],
    )
    if r.returncode == 0:
        os.replace(out + ".tmp.mp4", out)
        os.remove(raw)
    return r.returncode == 0


def step_encode():
    raws = sorted(e.path for e in os.scandir(f"{W}/media/raw"))
    with Pool(8) as p:
        print(collections.Counter(p.map(encode, raws)))


def usable_rows():
    """Pool rows whose photo and video were both downloaded."""
    return [
        r
        for r in load("pool.json")
        if os.path.exists(f"{W}/media/video/{key(r['file'])}.mp4")
        and os.path.exists(f"{W}/media/image/{key(photo_of(r))}.jpg")
    ]


# ---------------------------------------------------------------- frame match
def frame_match(pair):
    """Is the photo (or a crop of it) a frame of the video? Over frames sampled at
    1 fps (at most 240): the smallest pHash distance, and the largest NCC of the photo
    warped onto the frame by a SIFT + RANSAC similarity transform."""
    import cv2
    import numpy as np

    cv2.setNumThreads(1)

    def phash(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        d = cv2.dct(g)[:8, :8]
        return (d > np.median(d)).flatten()

    def shrink(img, maxside=640):
        s = maxside / max(img.shape[:2])
        if s >= 1:
            return img
        size = (int(img.shape[1] * s), int(img.shape[0] * s))
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    cap = cv2.VideoCapture(pair["video"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(cap.get(cv2.CAP_PROP_FPS) or 25)))
    if n and n / step > 240:
        step = max(1, n // 240)
    frames, i = [], 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                frames.append(f)
        i += 1

    sift = cv2.SIFT_create(nfeatures=1500)
    photo = shrink(cv2.imread(pair["image"]))
    pg = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    kp, dp = sift.detectAndCompute(pg, None)
    hp = phash(photo)
    best_phash, best_ncc = 64, -1.0
    for f in map(shrink, frames):
        best_phash = min(best_phash, int((phash(f) != hp).sum()))
        if dp is None or len(kp) < 8:
            continue
        fg = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        kf, df = sift.detectAndCompute(fg, None)
        if df is None or len(kf) < 8:
            continue
        good = {}  # ratio test, one match per frame keypoint
        for m in cv2.BFMatcher(cv2.NORM_L2).knnMatch(dp, df, k=2):
            if len(m) < 2:
                continue
            a, b = m
            if a.distance < 0.7 * b.distance and (
                a.trainIdx not in good or a.distance < good[a.trainIdx].distance
            ):
                good[a.trainIdx] = a
        if len(good) < 8:
            continue
        src = np.float32([kp[g.queryIdx].pt for g in good.values()])
        dst = np.float32([kf[g.trainIdx].pt for g in good.values()])
        A, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if A is None:
            continue
        inl = src[mask.ravel() > 0]
        spread = (
            float(np.ptp(inl[:, 0]) * np.ptp(inl[:, 1]) / pg.size) if len(inl) else 0
        )
        scale = np.sqrt(abs(np.linalg.det(A[:, :2])))
        if not (0.1 <= scale <= 10 and len(inl) >= 12 and spread >= 0.005):
            continue  # degenerate transform
        size = fg.shape[::-1]
        warped = cv2.warpAffine(
            pg.astype(np.float32), A, size, flags=cv2.INTER_LINEAR, borderValue=-1
        )
        ones = np.ones_like(pg, np.float32)
        inside = cv2.warpAffine(ones, A, size, flags=cv2.INTER_NEAREST) > 0.5
        x, y = warped[inside], fg.astype(np.float32)[inside]
        if (
            inside.mean() >= 0.15
            and inside.sum() > 2000
            and x.std() > 1
            and y.std() > 1
        ):
            x, y = x - x.mean(), y - y.mean()
            ncc = (x * y).sum() / (np.sqrt((x**2).sum() * (y**2).sum()) + 1e-6)
            best_ncc = max(best_ncc, float(ncc))
    return {"qid": pair["qid"], "phash_min": best_phash, "ncc": round(best_ncc, 4)}


def step_framematch():
    pairs = [
        {
            "qid": qkey(r),
            "image": f"{W}/media/image/{key(photo_of(r))}.jpg",
            "video": f"{W}/media/video/{key(r['file'])}.mp4",
        }
        for r in usable_rows()
    ]
    with Pool(8) as pool, open(f"{W}/framematch.jsonl", "w") as out:
        for r in pool.imap_unordered(frame_match, pairs):
            out.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- licence check
def step_freeze():
    """Current Commons page text, categories (hidden ones too), licence and author."""
    rows = usable_rows()
    files = sorted({r["file"] for r in rows} | {photo_of(r) for r in rows})
    out = {}
    for batch in batches(files):
        rec = {
            f: {
                "wikitext": "",
                "categories": [],
                "license": None,
                "artist": None,
                "credit": None,
            }
            for f in batch
        }
        params = {
            "action": "query",
            "titles": "|".join("File:" + f for f in batch),
            "prop": "revisions|categories|imageinfo",
            "rvprop": "content",
            "rvslots": "main",
            "cllimit": "max",
            "iiprop": "extmetadata",
            "iiextmetadatalanguage": "en",
        }
        cont = {}
        while True:
            d = api("commons.wikimedia.org", {**params, **cont})
            norm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
            for p in d["query"]["pages"]:
                r = rec.get(norm.get(p["title"], p["title"])[5:])
                if r is None or p.get("missing"):
                    continue
                if p.get("revisions"):
                    r["wikitext"] = p["revisions"][0]["slots"]["main"]["content"]
                r["categories"] += [x["title"][9:] for x in p.get("categories", [])]
                if p.get("imageinfo"):
                    em = p["imageinfo"][0].get("extmetadata", {})
                    em = {k: v.get("value") for k, v in em.items()}
                    r["license"] = em.get("LicenseShortName")
                    r["artist"] = em.get("Artist")
                    r["credit"] = em.get("Credit")
            if "continue" not in d:
                break
            cont = d["continue"]
        out.update(rec)
    save(out, "freeze.json")


# ---------------------------------------------------------------- finalize
# the caption gives away the running time or file size of the video
LENGTH_IN_CAPTION = re.compile(
    r"\(\s*[^()]*\b\d+(\.\d+)?\s*(s|secs?|seconds?|mins?|minutes?)\b[^()]*\)"
    r"|\(\s*\d+(\.\d+)?\s*min\s*\)|\(\d+min\)|\b\d+([.,]\d+)?\s*(MB|MiB|KB|kB)\b"
    r"|\b\d+ ?m ?\d+ ?s\b|\bruntime\b|\b\d+-second video\b"
    r"|\b(one|two|three|half)[- ]minute video\b|\b(half )?minute video\b"
    r"|\b\d:\d\d\s*\.\s*$|\(\s*\d+:\d\d\s*[–-]\s*\d+:\d\d\s*\)|\(\s*\d+\s*minute\s*\)",
    re.I,
)
# the running time stated in other forms ("Length: 2 min, 56 sec", "T – 30 s through
# T + 40 s") or a position in the video ("at 1:43", "at 15 seconds"); checked after
# the de-duplication so that no other query changes
RUNNING_TIME = re.compile(
    r"\blength:\s*\d+\s*min|\bT\s*[–-]\s*\d+\s*s\b[^.]*\bT\s*\+\s*\d+\s*s\b"
    r"|\bat \d:[0-5]\d\b(?!\s*(?-i:[ap]\.?m\b|[A-Z]{2,4}\b))|\bat \d+ seconds\b",
    re.I,
)
VIRTUAL = re.compile(
    r"second life|machinima|avatars? from|virtual world|minecraft|roblox|schematic|"
    r"nebula|(?<!samsung )galax(y|ies)\b|high.harmonic|HHBreath",
    re.I,
)
# photos of artworks: the Commons author is an artist, or an old public-domain work
ARTIST = re.compile(
    r'title="[^"]*\b(painter|illustrator|artist|engraver|lithographer|draughtsman|'
    r"printmaker)\b",
    re.I,
)
OLD_PD = re.compile(r"Author died more than \d+ years ago|PD-Art|PD-old|PD Old", re.I)
ARTWORK = re.compile(
    r"painting|manuscript|illustrat|depiction|\bpl(ate)?\.? ?\d|taf\.?\d|woodcut|"
    r"engraving|caricature|portrait of|repro\. of|lithograph|artworks|propaganda|"
    r"cartoon|title page|insecta|avifauna|museum sk-|\bfol\. ?\d|psautier|"
    r"les peintres|hiroshige|agricola|tjost|letters, biblioteca|tsonkapa|depicted|"
    r"drawn by|watercolou?r",
    re.I,
)
DELETION = re.compile(
    r"deletion|copyright violation|copyvio|possibly unfree|no permission|"
    r"without source|no source|disputed copyright|unfree",
    re.I,
)
NC_ND = re.compile(r"non-?commercial|no-?derivs?\b|noderivatives|by-nc|by-nd", re.I)


def step_finalize():
    rows = usable_rows()
    videos, images, freeze = (
        load("videoinfo.json"),
        load("imageinfo.json"),
        load("freeze.json"),
    )
    fm = {r["qid"]: r for r in map(json.loads, open(f"{W}/framematch.jsonl"))}
    corpus = {r["file"] for r in rows}
    drop_v = dict(DECISIONS["videos"])  # the video and its queries
    drop_p = dict(DECISIONS["photos"])  # the queries; their videos stay in the corpus
    drop_q = dict(DECISIONS["queries"])

    for r in rows:
        m = fm[qkey(r)]
        if m["phash_min"] <= 8 or m["ncc"] >= 0.3:
            drop_q.setdefault(qkey(r), "photo is a frame of the video")
        if LENGTH_IN_CAPTION.search(r["caption"]):
            drop_q.setdefault(qkey(r), "caption gives the running time or file size")
        v_cats = videos[r["file"]].get("all_categories") or ""
        if VIRTUAL.search(v_cats + " " + r["file"]):
            drop_v.setdefault(r["file"], "synthetic video")
        photo, im = photo_of(r), images[photo_of(r)]
        artist, im_cats = im.get("artist") or "", im.get("all_categories") or ""
        blob = " ".join([photo, plain(im.get("description")), im_cats])
        if photo not in DECISIONS["artwork_rule_keep"] and (
            (ARTIST.search(artist) and "Unknown artist" not in artist)
            or (OLD_PD.search(im_cats) and ARTWORK.search(blob))
        ):
            drop_p.setdefault(photo, "photo is an artwork")

    def drop_file(f, why):
        (drop_v if f in corpus else drop_p).setdefault(f, why)

    for f, r in freeze.items():
        cats = [c for c in r["categories"] if DELETION.search(c)]
        page = re.sub(
            r"commercial or non-commercial", "", r["wikitext"] or "", flags=re.I
        )
        if cats or NC_ND.search(page):
            drop_file(f, "licence: " + (cats[0] if cats else "NC/ND on the file page"))
    for f in sorted(corpus):  # descriptions embedded in the file, e.g. from YouTube
        path = f"{W}/media/video/{key(f)}.mp4"
        tags = run(
            FFPROBE, *"-v error -show_entries format_tags -of json".split(), path
        )
        if NC_ND.search(tags.stdout):
            drop_v.setdefault(f, "licence: NC/ND in the file's description")
    for f in DECISIONS["no_author"]:
        drop_file(f, "licence: no author")
    by_hash = collections.defaultdict(list)  # same video uploaded under two names
    for f in corpus:
        data = open(f"{W}/media/video/{key(f)}.mp4", "rb").read()
        by_hash[hashlib.sha1(data).hexdigest()].append(f)
    for fs in by_hash.values():
        for f in sorted(fs, key=lambda f: int(videos[f]["pageid"]))[1:]:
            drop_v.setdefault(f, "duplicate video")

    counts, queries, seen = collections.Counter(), [], set()
    for r in rows:
        if r["file"] in drop_v:
            counts["video: " + drop_v[r["file"]]] += 1
        elif photo_of(r) in drop_p:
            counts["photo: " + drop_p[photo_of(r)]] += 1
        elif qkey(r) in drop_q:
            counts[drop_q[qkey(r)]] += 1
        elif qkey(r) not in seen:  # the same video embedded twice in an article
            seen.add(qkey(r))
            queries.append(r)
    # the same photo and caption with different target videos is ambiguous
    targets = collections.defaultdict(set)
    for r in queries:
        targets[(photo_of(r), r["caption"])].add(r["file"])
    kept = [r for r in queries if len(targets[(photo_of(r), r["caption"])]) == 1]
    counts["same photo and caption, another target"] += len(queries) - len(kept)
    queries = kept
    # One query per photo, then per caption, so that no two queries share an input
    # and each article gives one query.
    rng = random.Random(0)
    for name, group_key in (("photo", photo_of), ("caption", lambda r: r["caption"])):
        groups = collections.defaultdict(list)
        for r in queries:
            groups[group_key(r)].append(r)
        keep = {qkey(rng.choice(g)) for g in groups.values()}
        counts[f"{name} already used by another query"] += len(queries) - len(keep)
        queries = [r for r in queries if qkey(r) in keep]
    kept = [r for r in queries if not RUNNING_TIME.search(r["caption"])]
    counts["caption gives the running time or file size"] += len(queries) - len(kept)
    queries = kept

    # Only the video next to the caption is relevant, so no other video of the same
    # article may be in the corpus: it could fit the caption as well. Queries whose
    # article also embeds the target of another query are dropped first, then the
    # other videos of the remaining articles.
    embedded = collections.defaultdict(set)  # article -> all videos embedded in it
    for r in load("candidates.json"):
        embedded[r["pageid"]].add(r["file"])
    targets = {r["file"] for r in queries}
    kept = [r for r in queries if not (embedded[r["pageid"]] & targets) - {r["file"]}]
    counts["article also embeds another query's target"] += len(queries) - len(kept)
    queries = kept
    targets = {r["file"] for r in queries}
    same_article = set().union(*(embedded[r["pageid"]] for r in queries)) - targets

    files = sorted(corpus - set(drop_v) - same_article)
    # Two words ("Aerial video", "In Japan") rarely say which footage is meant. The
    # videos of these queries stay in the corpus.
    kept = [r for r in queries if len(r["caption"].split()) > 2]
    counts["caption of at most two words"] += len(queries) - len(kept)
    queries = kept
    save(queries, "final_queries.json")
    save(files, "final_corpus.json")
    for k, n in sorted(counts.items()):
        print(f"{n:5d}  {k}")
    print(
        f"queries {len(rows)} -> {len(queries)}, corpus {len(corpus)} -> {len(files)}"
    )


# ---------------------------------------------------------------- strip metadata
def strip_video(f):
    run(
        *[FFMPEG, "-v", "error", "-y", "-i", f"{W}/media/video/{key(f)}.mp4"],
        *["-map", "0:v:0", "-c", "copy", "-map_metadata", "-1"],
        *["-map_metadata:s:v:0", "-1", "-map_chapters", "-1", "-fflags", "+bitexact"],
        *["-movflags", "+faststart", f"{W}/media/clean/video/{key(f)}.mp4"],
    ).check_returncode()


def strip_jpeg(name):
    """Drop EXIF/XMP (APP1), IPTC (APP13), other APPn and comments; keep JFIF (APP0),
    the ICC profile (APP2) and APP14. The image data is untouched."""
    b = open(f"{W}/media/image/{key(name)}.jpg", "rb").read()
    out, i = bytearray(b[:2]), 2
    while i < len(b):
        m = b[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0xDA:
            out += b[i:]
            break
        seg = b[i : i + 2 + int.from_bytes(b[i + 2 : i + 4], "big")]
        app = 0xE0 <= m <= 0xEF
        icc = m == 0xE2 and seg[4:16].startswith(b"ICC_PROFILE")
        if (not app and m != 0xFE) or m in (0xE0, 0xEE) or icc:
            out += seg
        i += len(seg)
    open(f"{W}/media/clean/image/{key(name)}.jpg", "wb").write(bytes(out))


def step_strip():
    queries, files = load("final_queries.json"), load("final_corpus.json")
    for d in ("video", "image"):
        os.makedirs(f"{W}/media/clean/{d}", exist_ok=True)
    with Pool(8) as p:
        p.map(strip_video, files, chunksize=4)
        p.map(strip_jpeg, sorted({photo_of(r) for r in queries}), chunksize=16)


# ---------------------------------------------------------------- write
README_HEADER = """---
license:
- cc-by-sa-4.0
- cc-by-4.0
- cc0-1.0
- other
license_name: per-file-licences
license_link: https://huggingface.co/datasets/mteb/WikiVideoCaptionIT2VRetrieval/blob/main/attribution.csv
language:
- en
tags:
- mteb
- retrieval
- video
- image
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
EMAIL = re.compile(
    r"[\w.+-]+(@|\s+at\s+|\s*\(at\)\s*)[\w-]+(\.|\s+dot\s+)[\w.-]+", re.I
)


def step_write():
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = f"{W}/hf"
    rows, files = load("final_queries.json"), load("final_corpus.json")
    videos, images = load("videoinfo.json"), load("imageinfo.json")
    freeze, domains = load("freeze.json"), load("domains.json")

    def author(f, info):
        # e-mail addresses in the author field are replaced by the uploader name
        name = plain(freeze[f]["artist"]) or DECISIONS["author_fill"].get(f, "")
        return EMAIL.sub(info["uploader"] or "", name)

    def credit(f, info):
        return EMAIL.sub(info["uploader"] or "", plain(freeze[f]["credit"]))

    def licence(f):
        return plain(freeze[f]["license"])

    def read(path):
        return {"bytes": open(path, "rb").read(), "path": None}

    def table(rows, schema, features):
        meta = {"huggingface": json.dumps({"info": {"features": features}})}
        return pa.Table.from_pylist(rows, schema=schema).replace_schema_metadata(meta)

    # random ids, independent for queries and videos
    perm = list(range(1, len(files) + 1))
    random.Random(1).shuffle(perm)
    cid = {f: f"v{n:04d}" for f, n in zip(files, perm)}
    perm = list(range(1, len(rows) + 1))
    random.Random(2).shuffle(perm)
    qid = {qkey(r): f"q{n:04d}" for r, n in zip(rows, perm)}

    string = {"dtype": "string", "_type": "Value"}
    media = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    corpus_schema = pa.schema([("id", pa.string()), ("video", media)])
    corpus_features = {"id": string, "video": {"_type": "Video"}}
    for d in ("corpus", "queries", "qrels"):
        os.makedirs(f"{out}/{d}", exist_ok=True)

    files = sorted(files, key=lambda f: cid[f])
    n_shards = -(-len(files) // 200)
    attribution = []
    for shard in range(n_shards):
        path = f"{out}/corpus/test-{shard:05d}-of-{n_shards:05d}.parquet"
        writer = None
        for f in files[shard * 200 : (shard + 1) * 200]:
            video = read(f"{W}/media/clean/video/{key(f)}.mp4")
            t = table([{"id": cid[f], "video": video}], corpus_schema, corpus_features)
            writer = writer or pq.ParquetWriter(path, t.schema)
            writer.write_table(t)  # one row group per video
            attribution.append(
                {
                    "role": "corpus video",
                    "id": cid[f],
                    "file": "File:" + f,
                    "source_url": videos[f]["descurl"],
                    "author": author(f, videos[f]),
                    "credit": credit(f, videos[f]),
                    "license": licence(f),
                    "license_url": videos[f].get("license_url") or "",
                    "changes": "from the Commons WebM transcode: audio removed, short "
                    "side <= 480 px, <= 30 fps, re-encoded H.264, file metadata removed",
                }
            )
        writer.close()

    queries, qrels, metadata = [], [], []
    for r in sorted(rows, key=lambda r: qid[qkey(r)]):
        i, photo, article = qid[qkey(r)], photo_of(r), r["title"]
        article_url = f"https://en.wikipedia.org/w/index.php?oldid={r['revid']}"
        image = read(f"{W}/media/clean/image/{key(photo)}.jpg")
        queries.append({"id": i, "text": r["caption"], "image": image})
        qrels.append({"query-id": i, "corpus-id": cid[r["file"]], "score": 1})
        metadata.append(
            {
                "id": i,
                "corpus_id": cid[r["file"]],
                "article": article,
                "article_pageid": int(r["pageid"]),
                "article_revid": int(r["revid"]),
                "article_url": article_url,
                "caption_markup": r["caption_raw"],
                "embed_context": r["ctx"],
                "video_file": r["file"],
                "video_pageid": int(videos[r["file"]]["pageid"]),
                "image_file": photo,
                "duration": float(r["duration"]),
                "domain": domains.get(str(r["pageid"]), ""),
                "video_license": licence(r["file"]),
                "image_license": licence(photo),
                "video_uploader": r["video_uploader"],
                "image_uploader": r["image_uploader"],
            }
        )
        attribution.append(
            {
                "role": "query image",
                "id": i,
                "file": "File:" + photo,
                "source_url": images[photo]["descurl"],
                "author": author(photo, images[photo]),
                "credit": credit(photo, images[photo]),
                "license": licence(photo),
                "license_url": images[photo].get("license_url") or "",
                "changes": "Commons thumbnail (<= 960 px wide), EXIF/XMP/IPTC removed "
                "(pixels unchanged)",
            }
        )
        attribution.append(
            {
                "role": "query caption",
                "id": i,
                "file": "",
                "source_url": article_url,
                "author": "English Wikipedia contributors",
                "credit": "",
                "license": "CC BY-SA 4.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "changes": "wiki markup rendered to plain text",
            }
        )

    query_schema = pa.schema(
        [("id", pa.string()), ("text", pa.string()), ("image", media)]
    )
    query_features = {"id": string, "text": string, "image": {"_type": "Image"}}
    for k in range(0, len(queries), 500):
        t = table(queries[k : k + 500], query_schema, query_features)
        pq.write_table(t, f"{out}/queries/test-{k // 500:05d}.parquet")
    qrels_schema = pa.schema(
        [("query-id", pa.string()), ("corpus-id", pa.string()), ("score", pa.int64())]
    )
    qrels_features = {
        "query-id": string,
        "corpus-id": string,
        "score": {"dtype": "int64", "_type": "Value"},
    }
    t = table(qrels, qrels_schema, qrels_features)
    pq.write_table(t, f"{out}/qrels/test-00000.parquet")
    pq.write_table(pa.Table.from_pylist(metadata), f"{out}/query_metadata.parquet")
    pq.write_table(pa.Table.from_pylist(attribution), f"{out}/attribution.parquet")
    with open(f"{out}/attribution.csv", "w", newline="") as fo:
        writer = csv.DictWriter(fo, fieldnames=list(attribution[0]))
        writer.writeheader()
        writer.writerows(attribution)
    open(f"{out}/README.md", "w").write(README_HEADER)
    print("queries", len(queries), "corpus", len(files))


STEPS = [
    "articles",
    "wikitext",
    "parse",
    "fileinfo",
    "select",
    "download",
    "encode",
    "framematch",
    "freeze",
    "finalize",
    "strip",
    "write",
]

if __name__ == "__main__":
    W = os.path.abspath(sys.argv[1])
    os.makedirs(W, exist_ok=True)
    for step in sys.argv[2:] or STEPS:
        globals()["step_" + step]()
