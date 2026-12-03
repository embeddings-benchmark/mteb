"""Build the Sudan-MM image + audio to category classification dataset.

Reads ``images.csv`` of ``IndabaXSudan/Sudan-MM``, keeps the photos that have
both a category label and a spoken Sudanese Arabic caption, validates every
image and recording, re-encodes them to a compact form and writes a ``train``
and a ``test`` split.

Run from the repository root::

    python -m scripts.data.sudan_mm.create_data --raw-dir=results/sudan_mm/raw --push

``--raw-dir`` is a local snapshot of the source repository (``images.csv``,
``data/images`` and ``labels/images``). Every run writes a per-row JSONL and a
summary JSON to ``--log-dir``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import re
import subprocess
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Audio, ClassLabel, Dataset, DatasetDict, Features, Image, Value
from huggingface_hub import DatasetCard, HfApi
from PIL import ExifTags, ImageOps
from PIL import Image as PILImage
from torchcodec.decoders import AudioDecoder
from torchcodec.encoders import AudioEncoder

logger = logging.getLogger(__name__)

SOURCE_REPO = "IndabaXSudan/Sudan-MM"
SOURCE_REVISION = "4c7cade7b573e67b8a0e39e452557fae110818cb"
TARGET_NAME = "SudanMM-ImageAudio-Classification-MTEB"
UNLABELLED = "Uncategorized"
CATEGORIES = [
    "Agriculture & Livestock",
    "Food & Drinks",
    "Local Culture & Objects",
    "Marketplaces",
    "Nature & Landscape",
    "Public Spaces & Infrastructure",
    "Rural & Daily Life",
    "Transportation",
    "Urban & City Life",
]
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 90
SAMPLE_RATE = 16000
MIN_SECONDS = 1.0
MAX_SECONDS = 30.0
MIN_PEAK = 0.01
NEAR_DUPLICATE_BITS = 4
TRAIN_PER_CLASS = 24
TEST_CAP_PER_CLASS = 150

_ARABIC_MARKS = re.compile(r"[ً-ٰٟـ]")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)


class RowError(ValueError):
    """A source row that fails validation and is excluded."""


def normalise_caption(text: str) -> str:
    """Strip diacritics, tatweel and punctuation so equal captions compare equal."""
    text = unicodedata.normalize("NFKC", text)
    text = _ARABIC_MARKS.sub("", text)
    return " ".join(_NON_WORD.sub(" ", text).split())


def difference_hash(image: PILImage.Image) -> int:
    """64-bit difference hash, used to group near-identical photos."""
    small = image.convert("L").resize((9, 8), PILImage.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return bits


def process_image(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Validate a photo and return a resized RGB JPEG without metadata.

    Raises:
        RowError: if the file is missing or does not decode.
    """
    if not path.is_file():
        raise RowError("image file missing")
    try:
        with PILImage.open(path) as probe:
            probe.verify()
        with PILImage.open(path) as source:
            source_format = source.format
            source_size = source.size
            exif = source.getexif()
            camera = " ".join(
                str(exif.get(tag) or "").strip()
                for tag in (ExifTags.Base.Make, ExifTags.Base.Model)
            ).strip()
            software = str(exif.get(ExifTags.Base.Software) or "")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except RowError:
        raise
    except Exception as error:
        raise RowError(f"image does not decode: {type(error).__name__}") from error
    if max(image.size) > MAX_IMAGE_SIDE:
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), PILImage.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    data = buffer.getvalue()
    info = {
        "image_source_format": source_format,
        "image_source_width": source_size[0],
        "image_source_height": source_size[1],
        "image_source_bytes": path.stat().st_size,
        "image_exif_camera": camera,
        "image_exif_software": software,
        "image_width": image.size[0],
        "image_height": image.size[1],
        "image_bytes": len(data),
        "image_dhash": f"{difference_hash(image):016x}",
        "image_source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return data, info


def process_audio(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Validate a recording and return it as 16 kHz mono FLAC.

    Raises:
        RowError: if the file is missing, does not decode, is silent or has an
            implausible duration.
    """
    if not path.is_file():
        raise RowError("audio file missing")
    try:
        probe = AudioDecoder(str(path))
        source_rate = probe.metadata.sample_rate
        source_channels = probe.metadata.num_channels
        codec = probe.metadata.codec
        header_seconds = probe.metadata.duration_seconds or 0.0
    except Exception as error:
        raise RowError(f"audio does not open: {type(error).__name__}") from error
    # Many source MP3 files end in a padding frame that the strict TorchCodec
    # decoder rejects, so the source is decoded with the FFmpeg command line.
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path)]
    command += ["-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE)]
    command += ["-f", "f32le", "-"]
    decoded = subprocess.run(command, capture_output=True, check=False)
    if decoded.returncode != 0 or not decoded.stdout:
        raise RowError("audio does not decode")
    samples = torch.frombuffer(bytearray(decoded.stdout), dtype=torch.float32)[None]
    if samples.shape[-1] / SAMPLE_RATE < 0.9 * header_seconds:
        raise RowError("audio decodes only partially")
    seconds = samples.shape[-1] / SAMPLE_RATE
    peak = float(samples.abs().max()) if samples.numel() else 0.0
    if seconds < MIN_SECONDS:
        raise RowError(f"audio shorter than {MIN_SECONDS} s")
    if seconds > MAX_SECONDS:
        raise RowError(f"audio longer than {MAX_SECONDS} s")
    if peak < MIN_PEAK:
        raise RowError("audio is silent")
    encoded = AudioEncoder(samples.clamp(-1.0, 1.0), sample_rate=SAMPLE_RATE)
    data = encoded.to_tensor(format="flac").numpy().tobytes()
    check = AudioDecoder(data).get_all_samples()
    if check.sample_rate != SAMPLE_RATE or check.data.shape[-1] != samples.shape[-1]:
        raise RowError("re-encoded audio does not round-trip")
    info = {
        "audio_source_codec": codec,
        "audio_source_sampling_rate": source_rate,
        "audio_source_channels": source_channels,
        "audio_source_bytes": path.stat().st_size,
        "audio_source_seconds": round(header_seconds, 3),
        "audio_decoder_warnings": bool(decoded.stderr.strip()),
        "audio_seconds": round(seconds, 3),
        "audio_peak": round(peak, 4),
        "audio_rms": round(float(samples.pow(2).mean().sqrt()), 5),
        "audio_bytes": len(data),
        "audio_source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return data, info


class _Groups:
    """Union-find over row indices."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


def _order_key(seed: int, source_id: str) -> str:
    return hashlib.sha256(f"{seed}:{source_id}".encode()).hexdigest()


def assign_splits(rows: list[dict[str, Any]], seed: int) -> None:
    """Assign ``split`` in place, keeping groups of near-duplicates together.

    Photos that are near-identical (difference hash within a few bits) or that
    share a caption are grouped, and a whole group goes to one split. Per
    category, the test split takes at most ``TEST_CAP_PER_CLASS`` items and
    leaves at least ``TRAIN_PER_CLASS`` items for training, with the test
    quota spread over the contributing teams in proportion to their share.
    """
    groups = _Groups(len(rows))
    by_key: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        for key in (
            ("caption", normalise_caption(row["caption_sudanese"])),
            ("audio", row["audio_source_sha256"]),
        ):
            if key[1]:
                groups.union(index, by_key.setdefault(key, index))
    hashes = [int(row["image_dhash"], 16) for row in rows]
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            if (hashes[left] ^ hashes[right]).bit_count() <= NEAR_DUPLICATE_BITS:
                groups.union(left, right)

    members: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        members[groups.find(index)].append(index)
    for root, indices in members.items():
        for index in indices:
            rows[index]["duplicate_group"] = rows[root]["source_id"]
            rows[index]["duplicate_group_size"] = len(indices)

    # a group with members in several categories cannot be split cleanly, so it trains
    per_category = Counter(row["category"] for row in rows)
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for root, indices in members.items():
        if len({rows[index]["category"] for index in indices}) > 1:
            for index in indices:
                rows[index]["split"] = "train"
            continue
        strata[rows[root]["category"], rows[root]["team"]].append(root)

    for (category, _team), roots in sorted(strata.items()):
        total = per_category[category]
        target = min(TEST_CAP_PER_CLASS, total - TRAIN_PER_CLASS)
        in_stratum = sum(len(members[root]) for root in roots)
        quota = round(in_stratum * target / total)
        roots.sort(key=lambda root: _order_key(seed, rows[root]["source_id"]))
        taken = 0
        for root in roots:
            size = len(members[root])
            split = "test" if taken + size <= quota else "train"
            taken += size if split == "test" else 0
            for index in members[root]:
                rows[index]["split"] = split


def build(raw_dir: Path, log_dir: Path, seed: int) -> tuple[DatasetDict, list[dict]]:
    with (raw_dir / "images.csv").open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))

    rows: list[dict[str, Any]] = []
    media: dict[str, tuple[bytes, bytes]] = {}
    seen_images: dict[str, str] = {}
    seen_audio: dict[str, str] = {}
    for source in source_rows:
        record: dict[str, Any] = {
            "source_id": source["image_id"],
            "team": source["team"],
            "category": source["category"],
            "secondary_category": source["secondary_category"],
            "caption_sudanese": source["caption_sudanese"].strip(),
            "caption_msa": source["caption_MSA"].strip(),
            "status": "dropped",
            "reason": "",
        }
        rows.append(record)
        try:
            if source["category"] == UNLABELLED or not source["category"]:
                raise RowError("no category label")
            if source["category"] not in CATEGORIES:
                raise RowError(f"unknown category {source['category']!r}")
            if not source["audio_path"]:
                raise RowError("no spoken caption")
            if not source["image_path"]:
                raise RowError("no image path")
            image_bytes, image_info = process_image(raw_dir / source["image_path"])
            record.update(image_info)
            audio_bytes, audio_info = process_audio(raw_dir / source["audio_path"])
            record.update(audio_info)
            first = seen_images.setdefault(
                image_info["image_source_sha256"], source["image_id"]
            )
            if first != source["image_id"]:
                raise RowError(f"exact duplicate of image {first}")
            first = seen_audio.setdefault(
                audio_info["audio_source_sha256"], source["image_id"]
            )
            if first != source["image_id"]:
                raise RowError(f"exact duplicate of recording {first}")
        except RowError as error:
            record["reason"] = str(error)
            continue
        record["status"] = "kept"
        media[source["image_id"]] = (image_bytes, audio_bytes)

    kept = [row for row in rows if row["status"] == "kept"]
    assign_splits(kept, seed)

    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "rows.jsonl").open("w", encoding="utf-8") as log:
        for row in rows:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")

    string = Value("string")
    features = Features(
        {
            "id": string,
            "image": Image(),
            "audio": Audio(sampling_rate=SAMPLE_RATE),
            "label": ClassLabel(names=CATEGORIES),
            "category": string,
            "team": string,
            "caption_sudanese": string,
            "caption_msa": string,
        }
    )
    splits = {}
    for split in ("train", "test"):
        chosen = sorted(
            (row for row in kept if row["split"] == split),
            key=lambda row: _order_key(seed, row["source_id"]),
        )
        splits[split] = Dataset.from_list(
            [
                {
                    "id": row["source_id"],
                    "image": {"bytes": media[row["source_id"]][0], "path": None},
                    "audio": {"bytes": media[row["source_id"]][1], "path": None},
                    "label": CATEGORIES.index(row["category"]),
                    "category": row["category"],
                    "team": row["team"],
                    "caption_sudanese": row["caption_sudanese"],
                    "caption_msa": row["caption_msa"],
                }
                for row in chosen
            ],
            features=features,
        )
    return DatasetDict(splits), rows


def _quantiles(values: list[float]) -> dict[str, float]:
    series = pd.Series(values)
    stats = {
        "min": series.min(),
        "p10": series.quantile(0.1),
        "median": series.median(),
        "mean": series.mean(),
        "p90": series.quantile(0.9),
        "max": series.max(),
        "total": series.sum(),
    }
    return {key: round(float(value), 3) for key, value in stats.items()}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    kept = [row for row in rows if row["status"] == "kept"]
    dropped = [row for row in rows if row["status"] == "dropped"]
    test = [row for row in kept if row["split"] == "test"]
    train = [row for row in kept if row["split"] == "train"]

    def count(items: list[dict], key: str) -> dict[str, int]:
        return dict(sorted(Counter(row[key] for row in items).items()))

    test_labels = Counter(row["category"] for row in test)
    return {
        "rows_considered": len(rows),
        "rows_kept": len(kept),
        "rows_dropped": len(dropped),
        "drop_reasons": dict(
            Counter(row["reason"].split(" Image_")[0] for row in dropped)
        ),
        "splits": {"train": len(train), "test": len(test)},
        "test_per_category": count(test, "category"),
        "train_per_category": count(train, "category"),
        "test_per_team": count(test, "team"),
        "train_per_team": count(train, "team"),
        "chance_accuracy": round(1 / len(CATEGORIES), 5),
        "majority_class_accuracy": round(max(test_labels.values()) / len(test), 5),
        "near_duplicate_groups": len(
            {row["duplicate_group"] for row in kept if row["duplicate_group_size"] > 1}
        ),
        "rows_in_near_duplicate_groups": sum(
            row["duplicate_group_size"] > 1 for row in kept
        ),
        "groups_spanning_splits": sum(
            len(splits) > 1
            for splits in pd.DataFrame(kept)
            .groupby("duplicate_group")["split"]
            .unique()
        ),
        "audio_seconds": _quantiles([row["audio_seconds"] for row in kept]),
        "audio_decoder_warnings": sum(row["audio_decoder_warnings"] for row in kept),
        "audio_source_codec": count(kept, "audio_source_codec"),
        "audio_source_sampling_rate": count(kept, "audio_source_sampling_rate"),
        "image_source_format": count(kept, "image_source_format"),
        "image_exif_camera": sum(bool(row["image_exif_camera"]) for row in kept),
        "image_exif_camera_per_team": dict(
            sorted(
                Counter(row["team"] for row in kept if row["image_exif_camera"]).items()
            )
        ),
        "kept_per_team": count(kept, "team"),
        "image_source_megabytes": round(
            sum(row["image_source_bytes"] for row in kept) / 1e6, 1
        ),
        "image_megabytes": round(sum(row["image_bytes"] for row in kept) / 1e6, 1),
        "audio_source_megabytes": round(
            sum(row["audio_source_bytes"] for row in kept) / 1e6, 1
        ),
        "audio_megabytes": round(sum(row["audio_bytes"] for row in kept) / 1e6, 1),
        "caption_sudanese_chars": _quantiles(
            [len(row["caption_sudanese"]) for row in kept]
        ),
        "empty_caption_sudanese": sum(not row["caption_sudanese"] for row in kept),
        "empty_caption_msa": sum(not row["caption_msa"] for row in kept),
    }


def dataset_card(summary: dict[str, Any]) -> str:
    card = Path(__file__).with_name("dataset_card.md").read_text(encoding="utf-8")
    table = "\n".join(
        f"| {name} | {summary['train_per_category'].get(name, 0)} | "
        f"{summary['test_per_category'].get(name, 0)} |"
        for name in CATEGORIES
    )
    reasons = "\n".join(
        f"| {reason} | {number} |" for reason, number in summary["drop_reasons"].items()
    )
    return card.format(
        source_repo=SOURCE_REPO,
        source_revision=SOURCE_REVISION,
        n_train=summary["splits"]["train"],
        n_test=summary["splits"]["test"],
        category_table=table,
        drop_table=reasons,
        majority=f"{100 * summary['majority_class_accuracy']:.1f}",
        audio_median=summary["audio_seconds"]["median"],
        audio_min=summary["audio_seconds"]["min"],
        audio_max=summary["audio_seconds"]["max"],
        n_groups=summary["near_duplicate_groups"],
        n_grouped=summary["rows_in_near_duplicate_groups"],
        n_exif=summary["image_exif_camera"],
        n_kept=summary["rows_kept"],
    )


def push(dataset: DatasetDict | None, summary: dict[str, Any], repo_name: str) -> dict:
    """Upload the splits and the card. With no dataset only the card is refreshed."""
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{repo_name}"
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    if dataset is not None:
        dataset.push_to_hub(repo_id)
    card = DatasetCard.load(repo_id)
    card.data.license = "apache-2.0"
    card.data.language = ["apd", "ar"]
    card.data.task_categories = ["image-classification", "audio-classification"]
    card.data.source_datasets = [SOURCE_REPO]
    card.data.pretty_name = "Sudan-MM image + spoken caption classification"
    card.text = dataset_card(summary)
    card.push_to_hub(repo_id, repo_type="dataset")
    info = api.dataset_info(repo_id)
    return {"repo_id": repo_id, "revision": info.sha, "private": bool(info.private)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument(
        "--log-dir", type=Path, default=Path("results/sudan_mm/create_data")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo-name", default=TARGET_NAME)
    parser.add_argument("--push", action="store_true")
    parser.add_argument(
        "--card-only",
        action="store_true",
        help="refresh the dataset card from the summary of an earlier run in --log-dir",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary_path = args.log_dir / "summary.json"
    if args.card_only:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["hub"] = push(None, summary, args.repo_name)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        logger.info(json.dumps(summary["hub"]))
        return

    started = time.time()
    dataset, rows = build(args.raw_dir, args.log_dir, args.seed)
    summary = summarise(rows)
    summary["parameters"] = {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "seed": args.seed,
        "max_image_side": MAX_IMAGE_SIDE,
        "jpeg_quality": JPEG_QUALITY,
        "sample_rate": SAMPLE_RATE,
        "min_seconds": MIN_SECONDS,
        "max_seconds": MAX_SECONDS,
        "min_peak": MIN_PEAK,
        "near_duplicate_bits": NEAR_DUPLICATE_BITS,
        "train_per_class": TRAIN_PER_CLASS,
        "test_cap_per_class": TEST_CAP_PER_CLASS,
    }
    if args.push:
        summary["hub"] = push(dataset, summary, args.repo_name)
    summary["seconds"] = round(time.time() - started, 1)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
