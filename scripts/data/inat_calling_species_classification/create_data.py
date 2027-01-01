"""Build INatCallingSpeciesImageAudioClassification from iNaturalist observations.

Each item is one research-grade observation with an open-licence photo and sound. Steps:

1. Observation metadata from the iNaturalist API v1: for each taxon, the 40 species with the most such
   observations, then the newest 150 observations per species, at most 3 per observer.
2. Up to 6 photos per observation ("medium" size), scored zero-shot with SigLIP2. The photo kept is the one with the
   highest score for the animal group, among those whose top prompt is that group.
3. The first sound per observation, converted with ffmpeg to mono 32 kHz FLAC, first 30 s.
4. Drop repeated media and rare species, split by observer (StratifiedGroupKFold, fold 0 is test) and drop test
   items with a same-species train item from the same day within 2 km.

Downloads are cached in WORK, so the script can be resumed. It needs ffmpeg on PATH and a GPU for step 2.
iNaturalist data changes over time, so a new run will not give exactly the uploaded data.

    python create_data.py --work inat_work --out INatCallingSpecies
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from datasets import Audio, Dataset, Features, Image, Value
from PIL import Image as PILImage
from sklearn.model_selection import StratifiedGroupKFold

API = "https://api.inaturalist.org/v1"
USER_AGENT = "mteb-dataset-builder/1.0 (+https://github.com/embeddings-benchmark/mteb)"
LICENCES = {"cc0": "CC0-1.0", "cc-by": "CC-BY-4.0", "cc-by-nc": "CC-BY-NC-4.0"}
# taxon id, SigLIP2 prompt of the animal, group name
TAXA = [
    ("20979", "frog", "Anura"),
    ("47651", "insect", "Orthoptera"),
    ("47744", "insect", "Cicadidae"),
]
PROMPTS = {
    "frog": "a photo of a frog or toad",
    "insect": "a photo of an insect, a cricket, katydid, grasshopper or cicada",
    "bird": "a photo of a bird",
    "mammal": "a photo of a mammal",
    "reptile": "a photo of a lizard, snake or turtle",
    "spectrogram": "a spectrogram of a sound recording",
    "screenshot": "a screenshot of a phone app or computer screen",
    "habitat": "a landscape photo of a pond, wetland, field or forest with no animal visible",
    "plant": "a close-up photo of plants or leaves",
    "dark": "a very dark photo taken at night",
    "sky": "a photo of the sky or trees",
}
# README.md gives the reason for each limit and how many observations and species it removes.
N_SPECIES = 40
MAX_OBS_PER_SPECIES = 150
MAX_PAGES = 29  # at most 29 x 200 = 5,800 observations scanned per species
MAX_OBS_PER_OBSERVER = 3
MAX_PHOTOS = 6
MIN_PER_SPECIES = 20
MIN_TRAIN, MIN_TEST = 8, 5
ROWS_PER_SHARD = 400
MAX_BYTES = 60_000_000
COLUMNS = [
    "label", "taxon_group", "observation_id", "observation_url", "observer_id", "observed_on", "photo_id",
    "photo_licence", "photo_attribution", "photo_url", "sound_id", "sound_licence", "sound_attribution",
    "sound_url", "sound_original_type",
]  # fmt: skip
INT_COLUMNS = {"observation_id", "observer_id", "photo_id", "sound_id"}


def api_get(session: requests.Session, cache: Path, url: str, params: dict) -> dict:
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(8):
        r = session.get(url, params=params, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(60 * (attempt + 1))
            continue
        r.raise_for_status()
        cache.write_text(r.text)
        time.sleep(1.1)  # the API asks for at most one request per second
        return r.json()
    raise RuntimeError(f"failed: {url}")


def collect_observations(work: Path, taxon: str) -> list[dict]:
    out_file = work / f"obs_{taxon}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    cache = work / "api_cache"
    cache.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    base = {
        "sounds": "true",
        "photos": "true",
        "quality_grade": "research",
        "captive": "false",
        "photo_license": ",".join(LICENCES),
        "sound_license": ",".join(LICENCES),
    }
    counts = api_get(
        session,
        cache / f"species_counts_{taxon}.json",
        f"{API}/observations/species_counts",
        {**base, "taxon_id": taxon, "per_page": 500},
    )
    species = [(r["taxon"]["id"], r["taxon"]["name"]) for r in counts["results"]]

    observations = []
    for taxon_id, name in species[:N_SPECIES]:
        per_observer: Counter = Counter()
        kept: list[dict] = []
        id_below = None
        for _ in range(MAX_PAGES):
            params = {
                **base,
                "taxon_id": taxon_id,
                "per_page": 200,
                "order_by": "id",
                "order": "desc",
            }
            if id_below:
                params["id_below"] = id_below
            page = api_get(
                session,
                cache / f"obs_{taxon_id}_{id_below or 'top'}.json",
                f"{API}/observations",
                params,
            )["results"]
            if not page:
                break
            for o in page:
                if o["taxon"]["id"] != taxon_id or o["taxon"]["rank"] != "species":
                    continue
                photos = [
                    p
                    for p in o["photos"]
                    if p.get("license_code") in LICENCES and not p.get("hidden")
                ]
                sounds = [
                    s
                    for s in o["sounds"]
                    if s.get("license_code") in LICENCES
                    and not s.get("hidden")
                    and s.get("file_url")
                ]
                observer = o["user"]["id"]
                if not photos or not sounds:
                    continue
                if per_observer[observer] >= MAX_OBS_PER_OBSERVER:
                    continue
                per_observer[observer] += 1
                kept.append(
                    {
                        "obs_id": o["id"],
                        "species": name,
                        "user_id": observer,
                        "observed_on": o.get("observed_on"),
                        "lat_lon": o.get("location"),
                        "uri": o["uri"],
                        "photos": [
                            {
                                "id": p["id"],
                                "license": p["license_code"],
                                "attribution": p["attribution"],
                                "url": p["url"],
                            }
                            for p in photos
                        ],
                        "sounds": [
                            {
                                "id": s["id"],
                                "license": s["license_code"],
                                "attribution": s["attribution"],
                                "url": s["file_url"],
                                "type": s.get("file_content_type"),
                            }
                            for s in sounds
                        ],
                    }
                )
            id_below = page[-1]["id"]
            if len(kept) >= MAX_OBS_PER_SPECIES or len(page) < 200:
                break
        observations += kept[:MAX_OBS_PER_SPECIES]
    out_file.write_text(json.dumps(observations))
    return observations


def download(url: str, dest: Path) -> bool:
    if dest.exists():
        return True
    for attempt in range(6):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=90)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code != 200 or len(r.content) > MAX_BYTES:
            return False
        dest.write_bytes(r.content)
        return True
    return False


def medium_url(url: str) -> str:
    return url.replace("/square.", "/medium.")  # longest side at most 500 px


def photo_file(work: Path, obs: dict, photo: dict) -> Path:
    return work / "photos" / f"{obs['obs_id']}_{photo['id']}.jpg"


def download_media(work: Path, observations: list[dict]) -> None:
    (work / "photos").mkdir(exist_ok=True)
    (work / "sounds").mkdir(exist_ok=True)
    jobs = [
        (medium_url(p["url"]), photo_file(work, o, p))
        for o in observations
        for p in o["photos"][:MAX_PHOTOS]
    ]
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda job: download(*job), jobs))
        list(pool.map(lambda o: convert_sound(work, o), observations))


def score_photos(work: Path) -> dict[str, dict[str, float] | None]:
    """Zero-shot SigLIP2 probabilities over PROMPTS for every downloaded photo."""
    import torch
    from transformers import AutoModel, AutoProcessor

    out_file = work / "photo_scores.json"
    scores = json.loads(out_file.read_text()) if out_file.exists() else {}
    files = sorted(f for f in (work / "photos").iterdir() if f.name not in scores)
    if not files:
        return scores
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    name = "google/siglip2-so400m-patch14-384"
    model = AutoModel.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(name)
    keys = list(PROMPTS)
    with torch.no_grad():
        text = processor(
            text=[PROMPTS[k] for k in keys],
            padding="max_length",
            max_length=64,
            return_tensors="pt",
        ).to(device)
        text_emb = model.get_text_features(**text)
        text_emb = getattr(text_emb, "pooler_output", text_emb)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        for i in range(0, len(files), 64):
            images, names = [], []
            for f in files[i : i + 64]:
                try:
                    images.append(PILImage.open(f).convert("RGB"))
                    names.append(f.name)
                except OSError:
                    scores[f.name] = None
            if not images:
                continue
            x = processor(images=images, return_tensors="pt").to(device)
            x["pixel_values"] = x["pixel_values"].to(dtype)
            image_emb = model.get_image_features(**x)
            image_emb = getattr(image_emb, "pooler_output", image_emb)
            image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
            logits = (image_emb @ text_emb.T).float() * model.logit_scale.exp().float()
            for n, row in zip(names, logits.softmax(-1).cpu().tolist()):
                scores[n] = {k: round(v, 4) for k, v in zip(keys, row)}
    out_file.write_text(json.dumps(scores))
    return scores


def convert_sound(work: Path, obs: dict) -> None:
    """First sound of the observation as mono 32 kHz FLAC, first 30 s."""
    flac = work / "sounds" / f"{obs['obs_id']}.flac"
    if flac.exists():
        return
    tmp = work / "sounds" / f"{obs['obs_id']}.tmp"
    if download(obs["sounds"][0]["url"], tmp):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(tmp), "-t", "30"]
        cmd += ["-ac", "1", "-ar", "32000", "-c:a", "flac", str(flac)]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0 or not flac.exists() or flac.stat().st_size < 1000:
            flac.unlink(missing_ok=True)
    tmp.unlink(missing_ok=True)


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(h))


def make_item(obs: dict, group: str, photo: dict, image: Path, sound: Path) -> dict:
    s = obs["sounds"][0]
    return {
        "image_path": image,
        "audio_path": sound,
        "label": obs["species"],
        "taxon_group": group,
        "observation_id": obs["obs_id"],
        "observation_url": obs["uri"],
        "observer_id": obs["user_id"],
        "observed_on": obs.get("observed_on") or "",
        "photo_id": photo["id"],
        "photo_licence": LICENCES[photo["license"]],
        "photo_attribution": photo["attribution"],
        "photo_url": medium_url(photo["url"]),
        "sound_id": s["id"],
        "sound_licence": LICENCES[s["license"]],
        "sound_attribution": s["attribution"],
        "sound_url": s["url"].split("?")[0],
        "sound_original_type": s.get("type") or "",
        "latlon": tuple(map(float, obs["lat_lon"].split(",")))
        if obs.get("lat_lon")
        else None,
    }


def select_items(
    work: Path, observations: dict[str, list[dict]], scores: dict
) -> list[dict]:
    """One item per observation with a usable photo and sound; repeated photos or sounds are dropped."""
    items = []
    seen = set()
    for taxon, animal, group in TAXA:
        for obs in sorted(observations[taxon], key=lambda o: o["obs_id"]):
            usable = [
                (s[animal], p)
                for p in obs["photos"][:MAX_PHOTOS]
                if (s := scores.get(photo_file(work, obs, p).name))
                and max(s, key=s.get) == animal
            ]
            if not usable:
                continue
            photo = max(usable, key=lambda x: x[0])[1]
            sound = work / "sounds" / f"{obs['obs_id']}.flac"
            if not sound.exists():
                continue
            image = photo_file(work, obs, photo)
            hashes = [
                ("audio", hashlib.md5(sound.read_bytes()).hexdigest()),
                ("image", hashlib.md5(image.read_bytes()).hexdigest()),
            ]
            if any(h in seen for h in hashes):
                continue
            seen.update(hashes)
            items.append(make_item(obs, group, photo, image, sound))
    return items


def split_items(items: list[dict]) -> dict[str, list[dict]]:
    counts = Counter(r["label"] for r in items)
    items = [r for r in items if counts[r["label"]] >= MIN_PER_SPECIES]
    labels = np.array([r["label"] for r in items])
    observers = np.array([r["observer_id"] for r in items])
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    train, test = next(sgkf.split(np.zeros(len(items)), labels, observers))

    # The same calling animal may have been recorded by two observers.
    train_by_day: dict[tuple[str, str], list[dict]] = {}
    for i in train:
        key = (items[i]["label"], items[i]["observed_on"])
        train_by_day.setdefault(key, []).append(items[i])

    def has_twin(r: dict) -> bool:
        others = train_by_day.get((r["label"], r["observed_on"]), [])
        return bool(r["latlon"]) and any(
            o["latlon"] and distance_km(r["latlon"], o["latlon"]) < 2 for o in others
        )

    test = [i for i in test if not has_twin(items[i])]
    n_train, n_test = Counter(labels[train]), Counter(labels[test])
    keep = {
        label
        for label in counts
        if n_train[label] >= MIN_TRAIN and n_test[label] >= MIN_TEST
    }
    return {
        split: [items[i] for i in idx if items[i]["label"] in keep]
        for split, idx in (("train", train), ("test", test))
    }


def to_dataset(items: list[dict]) -> Dataset:
    features = Features(
        {
            "image": Image(),
            "audio": Audio(sampling_rate=32000),
            **{c: Value("int64" if c in INT_COLUMNS else "string") for c in COLUMNS},
        }
    )
    rows = []
    for r in items:
        buffer = io.BytesIO()
        PILImage.open(r["image_path"]).convert("RGB").save(
            buffer, format="JPEG", quality=92
        )
        rows.append(
            {
                "image": {"bytes": buffer.getvalue(), "path": None},
                "audio": {
                    "bytes": r["audio_path"].read_bytes(),
                    "path": f"{r['observation_id']}.flac",
                },
                **{c: r[c] for c in COLUMNS},
            }
        )
    return Dataset.from_list(rows, features=features)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True, help="download cache")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    observations = {t: collect_observations(args.work, t) for t, _, _ in TAXA}
    download_media(args.work, [o for obs in observations.values() for o in obs])
    scores = score_photos(args.work)
    splits = split_items(select_items(args.work, observations, scores))

    (args.out / "data").mkdir(parents=True, exist_ok=True)
    attribution = []
    for split, items in splits.items():
        ds = to_dataset(items)
        n_shards = math.ceil(len(ds) / ROWS_PER_SHARD)
        for k in range(n_shards):
            shard = ds.select(
                range(k * ROWS_PER_SHARD, min(len(ds), (k + 1) * ROWS_PER_SHARD))
            )
            shard.to_parquet(
                args.out / "data" / f"{split}-{k:05d}-of-{n_shards:05d}.parquet"
            )
        attribution.append(
            pd.DataFrame([{"split": split} | {c: r[c] for c in COLUMNS} for r in items])
        )
        print(split, len(ds), "items")
    pd.concat(attribution).to_csv(args.out / "attribution.csv", index=False)


if __name__ == "__main__":
    main()
