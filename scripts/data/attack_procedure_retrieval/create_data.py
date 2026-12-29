"""Build ATTACKProcedureRetrieval from the official MITRE ATT&CK Enterprise release.

Source: ``enterprise-attack-20.2.json`` in https://github.com/mitre-attack/attack-stix-data,
pinned to a commit.

corpus  = every active technique and sub-technique, as name and description. A sub-technique's
          title includes its parent, as on the ATT&CK website ("Phishing: Spearphishing Link").
queries = the procedure examples ATT&CK added in 2026: one or two sentences by MITRE on how a
          threat group, campaign or piece of software used a technique.
qrels   = the technique MITRE filed the procedure example under, score 1. Examples with the same
          text are one query, relevant to each of their techniques.

Citations, links and code tags are removed from both sides. Dropped queries: texts that were
already in ATT&CK before 2026, and texts under six words, which don't describe a behaviour.

Usage:
  uv run python scripts/data/attack_procedure_retrieval/create_data.py --out work/attack
  hf upload <user>/ATTACKProcedureRetrieval work/attack --repo-type dataset
"""

from __future__ import annotations

import argparse
import html
import re
from collections import defaultdict
from pathlib import Path

import requests
from datasets import Dataset

COMMIT = "1a83e72713353005cd271abcf6a7ff18dae2e80f"
SOURCE = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
    f"{COMMIT}/enterprise-attack/enterprise-attack-20.2.json"
)
ADDED_SINCE = "2026-01-01"
MIN_QUERY_WORDS = 6

CARD = """---
license: other
license_name: mitre-attack-terms-of-use
license_link: https://attack.mitre.org/resources/legal-and-branding/terms-of-use/
language:
- en
task_categories:
- text-retrieval
tags:
- cybersecurity
- mitre-attack
- mteb
configs:
- config_name: corpus
  data_files:
  - split: test
    path: corpus/test.parquet
- config_name: queries
  data_files:
  - split: test
    path: queries/test.parquet
- config_name: default
  data_files:
  - split: test
    path: qrels/test.parquet
---

# ATTACKProcedureRetrieval

Given a sentence on what an attacker did, find the MITRE ATT&CK technique it is an example of.
Built from ATT&CK Enterprise 20.2 for [MTEB](https://github.com/embeddings-benchmark/mteb) with
`scripts/data/attack_procedure_retrieval/create_data.py`.

- `corpus`: {corpus} active techniques and sub-techniques (name and description)
- `queries`: {queries} procedure examples added to ATT&CK in 2026
- `default`: {qrels} relevance judgements, from the technique MITRE filed each example under

Citations, links and code tags are removed. Of the {procedures} examples added in 2026,
{merged} repeat the text of another one, {old} had the same text in ATT&CK before 2026 and
{short} have fewer than six words.

## License

The MITRE Corporation (MITRE) hereby grants you a non-exclusive, royalty-free license to use
ATT&CK® for research, development, and commercial purposes. Any copy you make for such purposes is
authorized provided that you reproduce MITRE's copyright designation and this license in any such
copy.

"© 2026 The MITRE Corporation. This work is reproduced and distributed with the permission of The
MITRE Corporation."
"""


def clean(text: str) -> str:
    text = re.sub(r"\(Citation:[^()]*(?:\([^()]*\)[^()]*)*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^()]*(?:\([^()]*\)[^()]*)*\)", r"\1", text)
    text = re.sub(r"</?code>|`", "", text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\s+", " ", html.unescape(text))
    return re.sub(r" ([.,])", r"\1", text).strip()


def attack_id(technique: dict) -> str:
    return next(
        ref["external_id"]
        for ref in technique["external_references"]
        if ref["source_name"] == "mitre-attack"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out

    response = requests.get(SOURCE, timeout=600)
    response.raise_for_status()
    active = {
        obj["id"]: obj
        for obj in response.json()["objects"]
        if not obj.get("revoked") and not obj.get("x_mitre_deprecated")
    }
    relationships = [obj for obj in active.values() if obj["type"] == "relationship"]
    techniques = {
        key: obj for key, obj in active.items() if obj["type"] == "attack-pattern"
    }
    parents = {
        rel["source_ref"]: techniques[rel["target_ref"]]["name"]
        for rel in relationships
        if rel["relationship_type"] == "subtechnique-of"
    }

    corpus = sorted(
        (
            {
                "_id": attack_id(obj),
                "title": f"{parents[key]}: {obj['name']}"
                if key in parents
                else obj["name"],
                "text": clean(obj["description"]),
            }
            for key, obj in techniques.items()
        ),
        key=lambda doc: doc["_id"],
    )

    relevant = defaultdict(set)
    added = defaultdict(list)
    for rel in relationships:
        if (
            rel["relationship_type"] == "uses"
            and rel["target_ref"] in techniques
            and rel["source_ref"] in active
            and rel.get("description")
        ):
            text = clean(rel["description"])
            relevant[text].add(attack_id(techniques[rel["target_ref"]]))
            added[text].append(rel["created"])

    procedures = sum(date >= ADDED_SINCE for dates in added.values() for date in dates)
    recent = [text for text, dates in added.items() if max(dates) >= ADDED_SINCE]
    new = [text for text in recent if min(added[text]) >= ADDED_SINCE]
    kept = sorted(text for text in new if len(text.split()) >= MIN_QUERY_WORDS)
    queries = [{"_id": f"q{i}", "text": text} for i, text in enumerate(kept)]
    qrels = [
        {"query-id": query["_id"], "corpus-id": technique, "score": 1}
        for query in queries
        for technique in sorted(relevant[query["text"]])
    ]

    for name, rows in (("corpus", corpus), ("queries", queries), ("qrels", qrels)):
        (out / name).mkdir(parents=True, exist_ok=True)
        Dataset.from_list(rows).to_parquet(out / name / "test.parquet")
    card = CARD.format(
        corpus=len(corpus),
        queries=len(queries),
        qrels=len(qrels),
        procedures=procedures,
        merged=procedures - len(recent),
        old=len(recent) - len(new),
        short=len(new) - len(kept),
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    print(card[card.index("# ATTACK") : card.index("## License")])


if __name__ == "__main__":
    main()
