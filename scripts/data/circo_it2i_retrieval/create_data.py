"""Build CIRCOIT2IRetrieval from the CIRCO validation annotations and the COCO 2017 unlabeled images.

A query is a reference photo and a relative caption, the corpus is all 123,403 COCO 2017 unlabeled photos and the
qrels are CIRCO's ground truths. Nothing is dropped. Images are kept as the original COCO JPEG files, so photos
under a NoDerivs licence are not modified. The attribution file lists the Flickr source and licence of every image;
Flickr author names come from the optional output of flickr_attribution.py.

    python create_data.py --work-dir circo_work --out circo_hf [--flickr-oembed circo_work/flickr_oembed.jsonl]

The download needs about 20 GB and so does the output.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import requests
from datasets import Dataset, Features, Image, Value

CIRCO_VAL_URL = "https://raw.githubusercontent.com/miccunifi/CIRCO/ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa/annotations/val.json"
COCO_INFO_URL = "http://images.cocodataset.org/annotations/image_info_unlabeled2017.zip"
COCO_IMAGES_URL = "http://images.cocodataset.org/zips/unlabeled2017.zip"
ND_LICENCES = {3, 6}  # COCO licence ids of BY-NC-ND and BY-ND
NC_LICENCES = {1, 2, 3}
SHARD_SIZE = 3000


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.rename(dest)
    return dest


def load_sources(work: Path) -> tuple[list[dict], dict, dict]:
    val = json.loads(download(CIRCO_VAL_URL, work / "val.json").read_text())
    info_zip = download(COCO_INFO_URL, work / "image_info_unlabeled2017.zip")
    with zipfile.ZipFile(info_zip) as z:
        info = json.loads(z.read("annotations/image_info_unlabeled2017.json"))
    licences = {lic["id"]: lic for lic in info["licenses"]}
    images = {im["id"]: im for im in info["images"]}
    return val, licences, images


def attribution_row(image: dict, licence: dict, oembed: dict) -> dict:
    flickr_id = image["flickr_url"].rsplit("/", 1)[1].split("_")[0]
    return {
        "id": str(image["id"]),
        "file_name": image["file_name"],
        "coco_url": image["coco_url"],
        "flickr_url": image["flickr_url"],
        "flickr_photo_id": flickr_id,
        "flickr_photo_page": f"https://www.flickr.com/photo.gne?id={flickr_id}",
        "licence_id": image["license"],
        "licence_name": licence["name"],
        "licence_url": licence["url"],
        "no_derivatives": image["license"] in ND_LICENCES,
        "non_commercial": image["license"] in NC_LICENCES,
        "width": image["width"],
        "height": image["height"],
        "date_captured": image["date_captured"],
        "flickr_author_name": oembed.get("author_name"),
        "flickr_author_url": oembed.get("author_url"),
        "flickr_web_page": oembed.get("web_page"),
        "flickr_current_licence": oembed.get("license"),
        "flickr_current_licence_url": oembed.get("license_url"),
        "flickr_lookup_status": oembed.get("status"),
        "in_corpus": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flickr-oembed", type=Path)
    args = parser.parse_args()
    out = args.out
    for sub in ("corpus", "queries", "qrels"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    val, licences, images = load_sources(args.work_dir)
    zf = zipfile.ZipFile(download(COCO_IMAGES_URL, args.work_dir / "unlabeled2017.zip"))
    names = {int(Path(n).stem): n for n in zf.namelist() if n.endswith(".jpg")}

    def image(i: int) -> dict:
        return {"bytes": zf.read(names[i]), "path": images[i]["file_name"]}

    corpus_features = Features({"id": Value("string"), "image": Image()})
    ids = sorted(images)
    n_shards = (len(ids) + SHARD_SIZE - 1) // SHARD_SIZE
    for s in range(n_shards):
        shard = ids[s * SHARD_SIZE : (s + 1) * SHARD_SIZE]
        Dataset.from_dict(
            {"id": [str(i) for i in shard], "image": [image(i) for i in shard]},
            features=corpus_features,
        ).to_parquet(out / f"corpus/validation-{s:05d}-of-{n_shards:05d}.parquet")

    queries, qrels, query_metadata = [], [], []
    for q in val:
        qid = f"q{q['id']}"
        ref = q["reference_img_id"]
        queries.append(
            {"id": qid, "text": q["relative_caption"].strip(), "image": image(ref)}
        )
        qrels += [
            {"query-id": qid, "corpus-id": str(g), "score": 1} for g in q["gt_img_ids"]
        ]
        query_metadata.append(
            {
                "id": qid,
                "circo_id": q["id"],
                "reference_img_id": ref,
                "target_img_id": q["target_img_id"],
                "gt_img_ids": [int(g) for g in q["gt_img_ids"]],
                "n_gt_original": len(q["gt_img_ids"]),
                "shared_concept": q["shared_concept"],
                "semantic_aspects": q["semantic_aspects"],
            }
        )
    query_features = Features(
        {"id": Value("string"), "text": Value("string"), "image": Image()}
    )
    Dataset.from_list(queries, features=query_features).to_parquet(
        out / "queries/validation-00000-of-00001.parquet"
    )
    Dataset.from_list(qrels).to_parquet(out / "qrels/validation-00000-of-00001.parquet")
    Dataset.from_list(query_metadata).to_parquet(out / "query_metadata.parquet")

    oembed = {}
    if args.flickr_oembed:
        for line in args.flickr_oembed.read_text().splitlines():
            r = json.loads(line)
            oembed[r["coco_id"]] = r
    attribution = Dataset.from_list(
        [
            attribution_row(
                images[i], licences[images[i]["license"]], oembed.get(i, {})
            )
            for i in ids
        ]
    )
    attribution.to_parquet(out / "attribution.parquet")
    attribution.to_pandas().to_csv(out / "attribution.csv", index=False)


if __name__ == "__main__":
    main()
