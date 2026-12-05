#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image as PILImage
from datasets import Audio, Dataset, DatasetDict, Image as HFImage, load_dataset
from huggingface_hub import create_repo
from tqdm import tqdm

SOURCE_REPO = "MVRL/TaxaBench-8k"
USER_AGENT = "TaxaBench-Classification-Dataset/2.0"


def download_file(
    session: requests.Session,
    url: str,
    *,
    timeout: int,
    max_bytes: int,
) -> bytes | None:
    if not isinstance(url, str) or not url.strip():
        return None

    try:
        with session.get(
            url.strip(),
            timeout=timeout,
            stream=True,
            headers={"User-Agent": USER_AGENT},
        ) as response:
            response.raise_for_status()
            chunks = []
            total_size = 0

            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total_size += len(chunk)
                if total_size > max_bytes:
                    return None
                chunks.append(chunk)

            content = b"".join(chunks)
            return content if content else None
    except requests.RequestException:
        return None


def validate_and_encode_image(image_bytes: bytes) -> bytes | None:
    try:
        with PILImage.open(BytesIO(image_bytes)) as image:
            image.load()
            output = BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=95)
            return output.getvalue()
    except Exception:
        return None


def validate_and_encode_audio(
    audio_bytes: bytes,
    *,
    ffmpeg_timeout: int,
) -> bytes | None:
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-vn",
                "-c:a",
                "flac",
                "-f",
                "flac",
                "pipe:1",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=ffmpeg_timeout,
            check=False,
        )

        encoded = result.stdout
        if result.returncode != 0 or not encoded.startswith(b"fLaC"):
            return None
        if len(encoded) < 100:
            return None
        return encoded
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None


def process_row(
    row: dict,
    *,
    timeout: int,
    ffmpeg_timeout: int,
    max_image_mb: int,
    max_audio_mb: int,
) -> dict:
    try:
        with requests.Session() as session:
            image_bytes = download_file(
                session,
                row["image_url"],
                timeout=timeout,
                max_bytes=max_image_mb * 1024 * 1024,
            )
            if image_bytes is None:
                return {"image": None, "audio": None, "label": row["label"]}

            image_bytes = validate_and_encode_image(image_bytes)
            if image_bytes is None:
                return {"image": None, "audio": None, "label": row["label"]}

            audio_bytes = download_file(
                session,
                row["audio_url"],
                timeout=timeout,
                max_bytes=max_audio_mb * 1024 * 1024,
            )
            if audio_bytes is None:
                return {"image": None, "audio": None, "label": row["label"]}

            audio_bytes = validate_and_encode_audio(
                audio_bytes,
                ffmpeg_timeout=ffmpeg_timeout,
            )
            if audio_bytes is None:
                return {"image": None, "audio": None, "label": row["label"]}

            return {
                "image": {"path": "image.jpg", "bytes": image_bytes},
                "audio": {"path": "audio.flac", "bytes": audio_bytes},
                "label": row["label"],
            }
    except Exception as exc:
        print(f"Failed to process example: {exc}")
        return {"image": None, "audio": None, "label": row["label"]}


def validate_audio_decoding(ds: Dataset) -> Dataset:
    valid_indices = []
    invalid_count = 0

    for index in tqdm(range(len(ds)), desc="Checking audio decoding"):
        try:
            samples = ds[index]["audio"]["array"]
            if samples is not None and len(samples) > 0:
                valid_indices.append(index)
            else:
                invalid_count += 1
        except Exception:
            invalid_count += 1

    print(f"Audio decode failures removed: {invalid_count}")
    return ds.select(valid_indices)


def filter_and_sample(
    ds: Dataset,
    *,
    min_per_class: int,
    max_per_class: int,
    seed: int,
) -> Dataset:
    rng = random.Random(seed)
    by_label: dict[str, list[int]] = defaultdict(list)

    for index, label in enumerate(ds["label"]):
        if isinstance(label, str) and label.strip():
            by_label[label].append(index)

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
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--num-proc", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--ffmpeg-timeout", type=int, default=120)
    parser.add_argument("--max-image-mb", type=int, default=20)
    parser.add_argument("--max-audio-mb", type=int, default=50)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    if args.min_per_class < 1:
        parser.error("--min-per-class must be at least 1")
    if args.max_per_class < 0:
        parser.error("--max-per-class cannot be negative")
    if args.num_proc < 1:
        parser.error("--num-proc must be at least 1")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("FFmpeg not found. Install it with: brew install ffmpeg")

    print(f"Loading {SOURCE_REPO} ({args.split})...")
    ds = load_dataset(SOURCE_REPO, split=args.split)
    print(f"Source examples: {len(ds)}")

    required = [args.image_col, args.audio_col, args.label_col]
    missing = [column for column in required if column not in ds.column_names]
    if missing:
        raise SystemExit(
            f"Missing columns: {missing}. Available columns: {ds.column_names}"
        )

    ds = ds.select_columns(required)
    ds = ds.rename_columns(
        {
            args.image_col: "image_url",
            args.audio_col: "audio_url",
            args.label_col: "label",
        }
    )
    ds = ds.filter(
        lambda row: (
            isinstance(row["image_url"], str)
            and bool(row["image_url"].strip())
            and isinstance(row["audio_url"], str)
            and bool(row["audio_url"].strip())
            and isinstance(row["label"], str)
            and bool(row["label"].strip())
        ),
        desc="Filtering missing URLs and labels",
    )

    print(f"Rows with URLs and labels: {len(ds)}")
    ds = ds.map(
        process_row,
        fn_kwargs={
            "timeout": args.timeout,
            "ffmpeg_timeout": args.ffmpeg_timeout,
            "max_image_mb": args.max_image_mb,
            "max_audio_mb": args.max_audio_mb,
        },
        num_proc=args.num_proc,
        remove_columns=ds.column_names,
        desc="Downloading and validating media",
    )
    ds = ds.filter(
        lambda row: row["image"] is not None and row["audio"] is not None,
        desc="Removing invalid media",
    )

    print(f"Valid image/audio pairs: {len(ds)}")
    if len(ds) == 0:
        raise SystemExit("No valid image/audio pairs remain.")

    ds = ds.cast_column("image", HFImage())
    ds = ds.cast_column("audio", Audio())
    ds = validate_audio_decoding(ds)

    if len(ds) == 0:
        raise SystemExit("No examples remain after audio decoding validation.")

    counts_before = Counter(ds["label"])
    classes_before = len(counts_before)
    ds = filter_and_sample(
        ds,
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    if len(ds) == 0:
        raise SystemExit("No examples remain after class filtering.")

    ds = ds.select_columns(["image", "audio", "label"])
    final_counts = Counter(ds["label"])

    print("\nFinal dataset statistics")
    print(f"Examples: {len(ds)}")
    print(f"Classes: {len(final_counts)}")
    print(f"Smallest class: {min(final_counts.values())}")
    print(f"Largest class: {max(final_counts.values())}")
    print(f"Classes removed: {classes_before - len(final_counts)}")
    print(f"Features: {ds.features}")

    assert set(ds.column_names) == {"image", "audio", "label"}
    assert min(final_counts.values()) >= args.min_per_class

    dataset_dict = DatasetDict({args.split: ds})

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("Set HF_TOKEN before pushing.")

        create_repo(
            args.repo_id,
            repo_type="dataset",
            token=token,
            exist_ok=True,
        )
        print(f"\nPushing to {args.repo_id}...")
        dataset_dict.push_to_hub(args.repo_id, token=token)
        print("Upload successful.")
    else:
        output_path = args.out_dir / args.split
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_dict.save_to_disk(output_path)
        print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
