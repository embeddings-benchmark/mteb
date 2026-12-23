"""Look up Flickr author names and current licences through Flickr's public oEmbed endpoint.

Covers the CIRCO validation reference and ground-truth photos and a fixed random sample of 300 other corpus photos.
Appends one JSON line per photo to --out, so it can be resumed. Pass the file to create_data.py with --flickr-oembed.

    python flickr_attribution.py --work-dir circo_work --out circo_work/flickr_oembed.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import requests
from create_data import load_sources

ALPHABET = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"
FIELDS = (
    "author_name",
    "author_url",
    "web_page",
    "license",
    "license_url",
    "license_id",
    "title",
)


def short_id(n: int) -> str:
    """Flickr's base-58 photo id, as used in flic.kr links."""
    s = ""
    while n:
        n, r = divmod(n, 58)
        s = ALPHABET[r] + s
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    val, _, images = load_sources(args.work_dir)
    needed = list(
        dict.fromkeys(i for q in val for i in [q["reference_img_id"], *q["gt_img_ids"]])
    )
    sample = random.Random(0).sample(sorted(set(images) - set(needed)), 300)
    done = set()
    if args.out.exists():
        done = {
            json.loads(line)["coco_id"] for line in args.out.read_text().splitlines()
        }

    session = requests.Session()
    session.headers["User-Agent"] = (
        "Mozilla/5.0 (compatible; dataset-attribution-script)"
    )
    with open(args.out, "a") as f:
        for coco_id in needed + sample:
            if coco_id in done:
                continue
            flickr_id = int(
                images[coco_id]["flickr_url"].rsplit("/", 1)[1].split("_")[0]
            )
            record = {
                "coco_id": coco_id,
                "flickr_id": str(flickr_id),
                "sampled_other": coco_id in sample,
            }
            for attempt in range(6):
                r = session.get(
                    "https://www.flickr.com/services/oembed/",
                    params={
                        "format": "json",
                        "url": f"https://flic.kr/p/{short_id(flickr_id)}",
                    },
                    timeout=60,
                )
                record["status"] = r.status_code
                if r.status_code == 200:
                    record.update({k: r.json().get(k) for k in FIELDS})
                    break
                if r.status_code in (404, 410):
                    break
                time.sleep(120 * (attempt + 1))
            # Other errors are retried on the next run.
            if record["status"] in (200, 404, 410):
                f.write(json.dumps(record) + "\n")
                f.flush()
            time.sleep(1.5)


if __name__ == "__main__":
    main()
