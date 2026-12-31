"""Build MTEB-BR/wikipedia-categories from the Portuguese Wikipedia (MediaWiki API).

Selection rule (crawled on 2026-05-24): for each (label, root category) in
``CATEGORIES``, collect article titles (namespace 0) by walking the category
graph up to depth 2 (stopping at 600 candidates), shuffle the candidates with a
single ``random.Random(42)`` shared across categories (in the order below), take
the first 200, fetch the plain-text intro via the ``extracts`` API
(``exintro``, ``explaintext``, ``exchars=500``) and keep extracts of at least 80
characters, truncated to 500 characters.

The category graph and the article intros change over time, so the crawl
cannot be repeated exactly. ``selection_manifest.jsonl`` records the title,
label and a SHA-256 prefix of the text of every published row, in order. By
default the script refetches the intros of those titles and reports which ones
still match; ``--crawl`` re-runs the selection rule. The published parquet stays
the reference copy.

    python scripts/data/wikipedia_pt_categories_clustering/create_data.py [--crawl]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

API = "https://pt.wikipedia.org/w/api.php"
USER_AGENT = "mteb-data-script/1.0 (https://github.com/embeddings-benchmark/mteb)"
TARGET_REPO = "MTEB-BR/wikipedia-categories"
PUBLISHED_REVISION = "ff433edc23c7e2dd3304da3fb7d0edba6356001a"
MANIFEST = Path(__file__).with_name("selection_manifest.jsonl")
PER_CATEGORY, DEPTH, SEED = 200, 2, 42
CATEGORIES = [
    ("História", "Categoria:História por país"),
    ("Geografia", "Categoria:Geografia por país"),
    ("Política", "Categoria:Política por país"),
    ("Esporte", "Categoria:Desportos coletivos"),
    ("Música", "Categoria:Música"),
    ("Cinema", "Categoria:Filmes por país"),
    ("Literatura", "Categoria:Literatura por país"),
    ("Religião", "Categoria:Religião"),
    ("Ciência", "Categoria:Ciências"),
    ("Tecnologia", "Categoria:Tecnologia"),
    ("Animais", "Categoria:Mamíferos"),
    ("Plantas", "Categoria:Plantas"),
    ("Medicina", "Categoria:Medicina"),
    ("Filosofia", "Categoria:Filosofia"),
    ("Astronomia", "Categoria:Astronomia"),
]


def _api(**params) -> dict:
    qs = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(f"{API}?{qs}", headers={"User-Agent": USER_AGENT})
    out = json.loads(urllib.request.urlopen(req, timeout=60).read())
    time.sleep(0.1)
    return out


def category_members(root: str, max_articles: int) -> list[str]:
    visited, articles = set(), []

    def walk(title: str, depth: int) -> None:
        if title in visited or depth > DEPTH or len(articles) >= max_articles:
            return
        visited.add(title)
        cont = None
        for _ in range(30):
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": title,
                "cmlimit": 200,
                "cmtype": "page|subcat",
            }
            if cont:
                params["cmcontinue"] = cont
            d = _api(**params)
            for m in d.get("query", {}).get("categorymembers", []):
                if m["ns"] == 0:
                    articles.append(m["title"])
                elif m["ns"] == 14 and depth < DEPTH:
                    walk(m["title"], depth + 1)
                if len(articles) >= max_articles:
                    return
            cont = d.get("continue", {}).get("cmcontinue")
            if not cont:
                break

    walk(root, 0)
    return list(dict.fromkeys(articles))


def extracts(titles: list[str]) -> dict[str, str]:
    out = {}
    for i in range(0, len(titles), 20):
        d = _api(
            action="query",
            prop="extracts",
            exintro=1,
            explaintext=1,
            exchars=500,
            titles="|".join(titles[i : i + 20]),
        )
        for p in d.get("query", {}).get("pages", []):
            if p.get("title") and (p.get("extract") or "").strip():
                out[p["title"]] = p["extract"].strip()
    return out


def crawl() -> pd.DataFrame:
    rng, rows = random.Random(SEED), []
    for label, root in CATEGORIES:
        members = category_members(root, max_articles=PER_CATEGORY * 3)
        rng.shuffle(members)
        for title, text in extracts(members[:PER_CATEGORY]).items():
            if len(text) >= 80:
                rows.append({"label": label, "title": title, "sentences": text[:500]})
    return pd.DataFrame(rows)


def from_manifest() -> pd.DataFrame:
    manifest = [json.loads(line) for line in MANIFEST.open(encoding="utf-8")]
    texts = extracts([m["title"] for m in manifest])
    rows, unchanged = [], 0
    for m in manifest:
        text = texts.get(m["title"], "")[:500]
        unchanged += (
            hashlib.sha256(text.encode()).hexdigest()[:16] == m["text_sha256_16"]
        )
        rows.append({"label": m["label"], "title": m["title"], "sentences": text})
    print(f"{unchanged}/{len(manifest)} intros unchanged since publication")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawl", action="store_true")
    args = ap.parse_args()
    data = crawl() if args.crawl else from_manifest()
    pub = pd.read_parquet(
        hf_hub_download(
            TARGET_REPO,
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=PUBLISHED_REVISION,
        )
    )
    print(
        f"rebuilt={len(data)} published={len(pub)} same_titles={set(data.title) == set(pub.title)}"
    )
