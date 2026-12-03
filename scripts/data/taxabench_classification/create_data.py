
#!/usr/bin/env python3
"""
Build an image + audio species classification dataset
from MVRL/TaxaBench-8k.

Output features:
    image: Image
    audio: Audio
    label: string (scientific species name)

Source columns:
    image_url
    sound_url
    scientific_name

The script downloads and embeds media bytes into the dataset.
It does NOT retain media URLs as the final dataset features.

Usage:
    export HF_TOKEN=...

    uv run python scripts/data/taxabench_classification/create_data.py \
        --repo-id mteb/TaxaBench-8k-classification \
        --push

Local:
    uv run python scripts/data/taxabench_classification/create_data.py

Dependencies:
    pip install datasets huggingface_hub requests pillow
"""

from __future__ import annotations

import argparse
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image as PILImage
from datasets import (
    Audio,
    Dataset,
    DatasetDict,
    Image as HFImage,
    load_dataset,
)
from huggingface_hub import create_repo


_SOURCE = "MVRL/TaxaBench-8k"

USER_AGENT = "TaxaBench-Classification-Dataset/1.0"

SUPPORTED_AUDIO_FORMATS = {
    "wav", "mp3", "ogg", "flac", "m4a", "aac", "opus", "webm"
}

SUPPORTED_IMAGE_FORMATS = {
    "jpg", "jpeg", "png", "webp", "bmp", "gif", "tiff"
}


def get_extension(url: str, fallback: str) -> str:
    """Extract a usable file extension from a URL."""
    path = urlparse(url).path
    extension = Path(path).suffix.lower().lstrip(".")

    if extension in SUPPORTED_IMAGE_FORMATS | SUPPORTED_AUDIO_FORMATS:
        return extension

    return fallback


def download_file(
    session: requests.Session,
    url: str,
    *,
    timeout: int,
    max_bytes: int,
) -> bytes | None:
    """Download a media file and return its bytes."""
    if not isinstance(url, str) or not url.strip():
        return None

    try:
        response = session.get(
            url.strip(),
            timeout=timeout,
            stream=True,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()

        chunks = []
        total_size = 0

        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue

            total_size += len(chunk)

            if total_size > max_bytes:
                return None

            chunks.append(chunk)

        content = b"".join(chunks)

        if not content:
            return None

        return content

    except (requests.RequestException, OSError):
        return None


def download_and_prepare_media(
    row: dict,
    *,
    timeout: int,
    max_image_mb: int,
    max_audio_mb: int,
) -> dict:
    """
    Download image and audio and return embedded media bytes.

    Hugging Face Image and Audio features accept dictionaries
    containing path and bytes.
    """
    with requests.Session() as session:

        image_url = row["image_url"]
        audio_url = row["audio_url"]

        image_ext = get_extension(image_url or "", "jpg")

        audio_format = str(row.get("audio_format") or "").lower().strip()
        audio_format = audio_format.lstrip(".")

        if audio_format not in SUPPORTED_AUDIO_FORMATS:
            audio_format = get_extension(audio_url or "", "wav")

        if audio_format not in SUPPORTED_AUDIO_FORMATS:
            audio_format = "wav"

        image_bytes = download_file(
            session,
            image_url,
            timeout=timeout,
            max_bytes=max_image_mb * 1024 * 1024,
        )

        if image_bytes is None:
            return {
                "image": None,
                "audio": None,
                "label": row["label"],
            }

        # Validate image content rather than trusting its URL.
        try:
            from io import BytesIO

            with PILImage.open(BytesIO(image_bytes)) as img:
                img.verify()

        except Exception:
            return {
                "image": None,
                "audio": None,
                "label": row["label"],
            }

        audio_bytes = download_file(
            session,
            audio_url,
            timeout=timeout,
            max_bytes=max_audio_mb * 1024 * 1024,
        )

        if audio_bytes is None:
            return {
                "image": None,
                "audio": None,
                "label": row["label"],
            }

        return {
            "image": {
                "path": f"image.{image_ext}",
                "bytes": image_bytes,
            },
            "audio": {
                "path": f"audio.{audio_format}",
                "bytes": audio_bytes,
            },
            "label": row["label"],
        }


def stratified_filter_and_sample(
    ds: Dataset,
    *,
    label_col: str,
    min_per_class: int,
    max_per_class: int,
    seed: int,
) -> Dataset:
    """
    Keep species with at least min_per_class examples
    and cap each species at max_per_class.
    """
    rng = random.Random(seed)

    by_label: dict[str, list[int]] = defaultdict(list)

    for idx, label in enumerate(ds[label_col]):
        if label is not None and str(label).strip():
            by_label[str(label)].append(idx)

    selected = []

    for label in sorted(by_label):
        indices = by_label[label]

        if len(indices) < min_per_class:
            continue

        if max_per_class > 0 and len(indices) > max_per_class:
            indices = rng.sample(indices, max_per_class)

        selected.extend(indices)

    selected.sort()

    return ds.select(selected)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an image + audio species classification dataset."
    )

    parser.add_argument(
        "--repo-id",
        default="mteb/TaxaBench-8k-classification",
    )

    parser.add_argument("--split", default="test")

    parser.add_argument("--image-col", default="image_url")
    parser.add_argument("--audio-col", default="sound_url")
    parser.add_argument("--label-col", default="scientific_name")

    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--max-per-class", type=int, default=50)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/taxabench_cls_mteb"),
    )

    parser.add_argument(
        "--num-proc",
        type=int,
        default=4,
        help="Number of parallel download workers.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP timeout in seconds.",
    )

    parser.add_argument(
        "--max-image-mb",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--max-audio-mb",
        type=int,
        default=50,
    )

    parser.add_argument("--push", action="store_true")

    args = parser.parse_args()

    if args.min_per_class < 1:
        parser.error("--min-per-class must be at least 1")

    if args.max_per_class < 0:
        parser.error("--max-per-class cannot be negative")

    if args.num_proc < 1:
        parser.error("--num-proc must be at least 1")

    print(f"Loading dataset: {_SOURCE}")

    ds = load_dataset(
        _SOURCE,
        split=args.split,
    )

    print(f"Loaded {len(ds)} source examples.")

    # Validate source columns.
    required_columns = [
        args.image_col,
        args.audio_col,
        args.label_col,
    ]

    for col in required_columns:
        if col not in ds.column_names:
            raise SystemExit(
                f"Column {col!r} not found in {_SOURCE}.\n"
                f"Available columns: {ds.column_names}"
            )

    # Keep only the relevant source columns.
    selected_columns = [
        args.image_col,
        args.audio_col,
        args.label_col,
    ]

    # sound_format is useful for identifying audio file formats.
    if "sound_format" in ds.column_names:
        selected_columns.append("sound_format")

    ds = ds.select_columns(selected_columns)

    rename_mapping = {
        args.image_col: "image_url",
        args.audio_col: "audio_url",
        args.label_col: "label",
    }

    if "sound_format" in ds.column_names:
        rename_mapping["sound_format"] = "audio_format"

    ds = ds.rename_columns(rename_mapping)

    # Remove rows with missing URLs or labels before downloading.
    ds = ds.filter(
        lambda row: (
            isinstance(row["image_url"], str)
            and bool(row["image_url"].strip())
            and isinstance(row["audio_url"], str)
            and bool(row["audio_url"].strip())
            and isinstance(row["label"], str)
            and bool(row["label"].strip())
        )
    )

    print(f"Rows with valid URLs and labels: {len(ds)}")

    # Download image and audio content.
    print("Downloading images and audio...")

    def process_row(row):
        return download_and_prepare_media(
            row,
            timeout=args.timeout,
            max_image_mb=args.max_image_mb,
            max_audio_mb=args.max_audio_mb,
        )

    ds = ds.map(
        process_row,
        num_proc=args.num_proc,
        remove_columns=ds.column_names,
        desc="Downloading media",
    )

    # Remove failed downloads.
    ds = ds.filter(
        lambda row: (
            row["image"] is not None
            and row["audio"] is not None
        ),
        desc="Removing unavailable media",
    )

    print(f"Rows with successfully downloaded media: {len(ds)}")

    # Convert embedded bytes into native Hugging Face features.
    ds = ds.cast_column("image", HFImage())
    ds = ds.cast_column("audio", Audio())

    # Stratified species filtering and sampling.
    ds = stratified_filter_and_sample(
        ds,
        label_col="label",
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    if len(ds) == 0:
        raise SystemExit(
            "No examples remain after filtering. "
            "Check media URLs and class thresholds."
        )

    num_classes = len(set(ds["label"]))

    print("\nDataset preparation complete.")
    print(f"Total examples: {len(ds)}")
    print(f"Number of species: {num_classes}")
    print(f"Features: {ds.features}")

    # Final sanity check: ensure the dataset has media features,
    # not URL string columns.
    assert "image" in ds.column_names
    assert "audio" in ds.column_names
    assert "label" in ds.column_names

    assert "image_url" not in ds.column_names
    assert "audio_url" not in ds.column_names

    dataset_dict = DatasetDict({
        args.split: ds,
    })

    if args.push:
        token = os.environ.get("HF_TOKEN")

        if not token:
            raise SystemExit("Set HF_TOKEN before pushing.")

        print(f"\nCreating/checking repository: {args.repo_id}")

        create_repo(
            args.repo_id,
            repo_type="dataset",
            token=token,
            exist_ok=True,
        )

        dataset_dict.push_to_hub(
            args.repo_id,
            token=token,
        )

        print(f"\nSuccessfully pushed: {args.repo_id}")

    else:
        args.out_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = args.out_dir / args.split

        dataset_dict.save_to_disk(output_path)

        print(f"\nDataset saved to: {output_path}")


if __name__ == "__main__":
    main()
