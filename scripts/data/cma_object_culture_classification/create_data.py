"""Build CMAObjectCultureImageTextClassification from the Cleveland Museum of Art Open Access API.

Input: the museum's photograph of a decorative-art or three-dimensional object and the text '<title>; <technique>',
with region names replaced by '[place]'. Label: one of 15 regions, from the museum's culture attribution.

Objects are capped at 5 per (region, title) and 600 per region, and split with StratifiedGroupKFold so that objects
of one accession lot, with the same title, technique and culture, or from one named series stay in the same split.
After the split, attributions naming a second country are dropped, and repeated images or texts keep only their first
copy (train before test). API pages and images are cached in WORK_DIR.

    python create_data.py --work-dir cma_work --out-dir CMAObjectCulture
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage
from sklearn.model_selection import StratifiedGroupKFold

API = "https://openaccess-api.clevelandart.org/api/artworks/"
API_FIELDS = (
    "id,accession_number,title,creation_date,creation_date_earliest,creation_date_latest,culture,technique,"
    "department,collection,type,description,wall_description,images,creators,share_license_status,tombstone"
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

OBJECT_TYPES = {
    "Ceramic", "Sculpture", "Textile", "Metalwork", "Jewelry", "Glass", "Jade", "Lacquer", "Ivory", "Enamel", "Silver",
    "Furniture and woodwork", "Embroidery", "Vessels", "Basketry", "Wood", "Amulets", "Stone", "Mask", "Arms and Armor",
    "Garment", "Lace", "Velvet", "Tapestry", "Carpet", "Lamp", "Musical Instrument", "Tools and Equipment",
    "Funerary Equipment", "Cosmetic Objects", "Scarabs", "Glyptic", "Spindle Whorl",
}  # fmt: skip
# first comma-separated part of the CMA culture string -> label
REGION_OF_CULTURE = {
    "China": "China", "Southeast China": "China", "Japan": "Japan", "Korea": "Korea", "Egypt": "Egypt",
    "Iran": "Iran", "Greece": "Greece", "Greek": "Greece", "Italy": "Italy", "Northern Italy": "Italy",
    "France": "France", "Southern France": "France", "Germany": "Germany", "England": "England", "Spain": "Spain",
    "America": "United States", "United States": "United States", "Peru": "Peru", "Central Andes": "Peru",
    "Mexico": "Mexico/Mesoamerica", "Mesoamerica": "Mexico/Mesoamerica", "Central Mexico": "Mexico/Mesoamerica",
    "India": "India", "Northern India": "India", "Northwestern India": "India", "Eastern India": "India",
    "Western India": "India", "South India": "India", "Central India": "India", "Mughal India": "India",
}  # fmt: skip
# replaced by '[place]' in the text
MASK_WORDS = [
    "China", "Chinese", "Japan", "Japanese", "Korea", "Korean", "Egypt", "Egyptian", "Iran", "Iranian", "Persia",
    "Persian", "Greece", "Greek", "Italy", "Italian", "France", "French", "Germany", "German", "England", "English",
    "Britain", "British", "Spain", "Spanish", "America", "American", "United States", "Peru", "Peruvian", "Mexico",
    "Mexican", "Mesoamerica", "Mesoamerican", "India", "Indian", "Mughal",
]  # fmt: skip
MASK_PATTERN = re.compile(
    r"\b("
    + "|".join(sorted(map(re.escape, MASK_WORDS), key=len, reverse=True))
    + r")\b",
    re.I,
)
# countries named after the first comma of a culture string; an object is dropped when one maps to another label
REGION_OF_COUNTRY = {
    "China": "China", "Japan": "Japan", "Korea": "Korea", "India": "India", "Iran": "Iran", "Persia": "Iran",
    "Egypt": "Egypt", "Greece": "Greece", "Italy": "Italy", "France": "France", "Spain": "Spain", "Germany": "Germany",
    "England": "England", "America": "United States", "Mexico": "Mexico/Mesoamerica",
    "Mesoamerica": "Mexico/Mesoamerica", "Peru": "Peru",
}  # fmt: skip
OTHER_COUNTRIES = [
    "Austria", "Belgium", "Netherlands", "Flanders", "Bohemia", "Hungary", "Chile", "Bolivia", "Ecuador", "Syria",
    "Iraq", "Central Asia", "Pakistan", "Scotland", "Turkey", "Afghanistan", "Tibet", "Nepal", "Portugal", "Switzerland",
]  # fmt: skip
COUNTRY_PATTERN = re.compile(
    r"\b(" + "|".join(list(REGION_OF_COUNTRY) + OTHER_COUNTRIES) + r")\b"
)
CAP_PER_TITLE = 5
CAP_PER_REGION = 600
ROWS_PER_SHARD = 500
COLUMNS = [
    "text", "label", "group", "cma_id", "accession_number", "culture", "title", "technique", "object_type",
    "department", "creation_date", "source_url", "img_url", "licence", "credit",
]  # fmt: skip


def fetch_pages(page_dir: Path) -> list[dict]:
    page_dir.mkdir(parents=True, exist_ok=True)
    for skip in range(0, 42000, 1000):
        path = page_dir / f"p_{skip}.json"
        if path.exists() and path.stat().st_size > 0:
            continue
        params = {
            "cc0": 1,
            "has_image": 1,
            "limit": 1000,
            "skip": skip,
            "fields": API_FIELDS,
        }
        response = requests.get(API, params=params, headers=HEADERS, timeout=300)
        response.raise_for_status()
        path.write_bytes(response.content)
        time.sleep(1)
    records = []
    for path in sorted(page_dir.glob("p_*.json")):
        records += json.loads(path.read_text())["data"]
    return records


def candidates(records: list[dict]) -> list[dict]:
    out = []
    for r in records:
        culture = r.get("culture") or []
        if (
            r.get("type") not in OBJECT_TYPES
            or r.get("share_license_status") != "CC0"
            or len(culture) != 1
        ):
            continue
        label = REGION_OF_CULTURE.get(culture[0].split(",")[0].strip())
        image_url = ((r.get("images") or {}).get("web") or {}).get("url")
        title, technique = (
            (r.get("title") or "").strip(),
            (r.get("technique") or "").strip(),
        )
        if (
            label is None
            or "Native" in culture[0]
            or not image_url
            or not title
            or not technique
        ):
            continue
        out.append(
            {
                "cma_id": r["id"],
                "accession_number": r["accession_number"],
                "label": label,
                "culture": culture[0],
                "title": title,
                "technique": technique,
                "object_type": r["type"],
                "department": r.get("department") or "",
                "creation_date": r.get("creation_date") or "",
                "img_url": image_url,
                "source_url": f"https://clevelandart.org/art/{r['accession_number']}",
                "licence": "CC0-1.0",
                "credit": (r.get("tombstone") or "")
                .split(". The Cleveland Museum of Art,")[-1]
                .strip(),
            }
        )
    return out


def download(item: dict, image_dir: Path) -> str:
    path = image_dir / f"{item['cma_id']}.jpg"
    if path.exists():
        return "ok"
    for attempt in range(5):
        try:
            response = requests.get(item["img_url"], headers=HEADERS, timeout=60)
            if response.status_code == 200:
                path.write_bytes(response.content)
                return "ok"
            if response.status_code in (403, 404):
                return "missing"
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    return "failed"


def groups(items: list[dict]) -> list[str]:
    """Join objects of one accession lot, with the same title, technique and culture, or from one series."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c in items:
        m = re.match(r"^(\d{4}\.\d+)", c["accession_number"])
        keys = [
            ("acc", m.group(1) if m else c["accession_number"]),
            ("tt", c["title"].lower(), c["technique"].lower(), c["culture"]),
        ]
        # e.g. "Fragment from Book of Textiles", "Human Head from a Large Curtain"
        series = re.search(r"\bfrom (?:an? |the )?(.+)$", c["title"], re.I)
        if series and len(series.group(1).split()) >= 2:
            keys.append(("series", series.group(1).lower().strip()))
        for k in keys:
            parent[find(("id", c["cma_id"]))] = find(k)
    return [str(find(("id", c["cma_id"]))) for c in items]


def names_second_country(item: dict) -> bool:
    rest = item["culture"].split(",", 1)[1] if "," in item["culture"] else ""
    return "North American Indian" in item["culture"] or any(
        REGION_OF_COUNTRY.get(m) != item["label"] for m in COUNTRY_PATTERN.findall(rest)
    )


def jpeg(path: Path) -> bytes:
    image = PILImage.open(path).convert("RGB")
    image.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def cap(items: list[dict]) -> list[dict]:
    random.seed(0)
    random.shuffle(items)
    per_title, by_label = Counter(), defaultdict(list)
    for c in items:
        key = (c["label"], c["title"].lower())
        if per_title[key] < CAP_PER_TITLE:
            per_title[key] += 1
            by_label[c["label"]].append(c)
    return [c for label in sorted(by_label) for c in by_label[label][:CAP_PER_REGION]]


def split(items: list[dict], image_dir: Path) -> dict[str, list[dict]]:
    group_keys = groups(items)
    for c, g in zip(items, group_keys):
        c["group"] = hashlib.md5(g.encode()).hexdigest()[:12]
    labels = np.array([c["label"] for c in items])
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    train, test = next(sgkf.split(np.zeros(len(items)), labels, group_keys))

    # Hash the pixels, as downloaded files can differ only in their metadata.
    pixel_md5 = [
        hashlib.md5(
            PILImage.open(image_dir / f"{c['cma_id']}.jpg").convert("RGB").tobytes()
        ).hexdigest()
        for c in items
    ]
    seen_images, seen_texts = set(), set()
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    for name, idx in (("train", train), ("test", test)):
        for i in idx:
            if pixel_md5[i] in seen_images or items[i]["text"] in seen_texts:
                continue
            seen_images.add(pixel_md5[i])
            seen_texts.add(items[i]["text"])
            if not names_second_country(items[i]):
                splits[name].append(items[i])
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    items = cap(candidates(fetch_pages(args.work_dir / "pages")))
    image_dir = args.work_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        status = list(pool.map(lambda c: download(c, image_dir), items))
    items = [c for c, s in zip(items, status) if s == "ok"]
    for c in items:
        c["text"] = MASK_PATTERN.sub("[place]", f"{c['title']}; {c['technique']}")

    features = Features(
        {
            "image": Image(),
            **{k: Value("int64" if k == "cma_id" else "string") for k in COLUMNS},
        }
    )
    (args.out_dir / "data").mkdir(parents=True, exist_ok=True)
    attribution = []
    for name, split_items in split(items, image_dir).items():
        rows = [
            {"image": {"bytes": jpeg(image_dir / f"{c['cma_id']}.jpg"), "path": None}}
            | {k: c[k] for k in COLUMNS}
            for c in split_items
        ]
        ds = Dataset.from_list(rows, features=features)
        n_shards = math.ceil(len(ds) / ROWS_PER_SHARD)
        for k in range(n_shards):
            rows_k = range(k * ROWS_PER_SHARD, min(len(ds), (k + 1) * ROWS_PER_SHARD))
            ds.select(rows_k).to_parquet(
                args.out_dir / "data" / f"{name}-{k:05d}-of-{n_shards:05d}.parquet"
            )
        attribution.append(
            pd.DataFrame(
                [{"split": name} | {k: c[k] for k in COLUMNS} for c in split_items]
            )
        )
        print(name, len(ds), "items")
    pd.concat(attribution).to_csv(args.out_dir / "attribution.csv", index=False)


if __name__ == "__main__":
    main()
