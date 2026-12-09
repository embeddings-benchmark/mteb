#!/usr/bin/env python3
"""Build an image+audio classification dataset from KeisukeImoto/MIAO.

MIAO pairs FSD50K audio clips with human-drawn onomatopoeic illustrations.

Each example contains:
  - image: onomatopoeic illustration
  - audio: corresponding FSD50K audio clip
  - label: sound-event class

Images and audio are paired using their set ID and FSD50K ID.

Creates one test split for MTEB cross-validation.

Usage:
  export HF_TOKEN=...
  uv run python scripts/data/miao_classification/create_data.py \
      --repo-id mteb/MIAO-IA2C \
      --push
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
import shutil
import wave
from collections import defaultdict
from pathlib import Path

from datasets import (
    Audio,
    ClassLabel,
    Dataset,
    DatasetDict,
    Features,
    Image,
    Value,
)
from huggingface_hub import create_repo, snapshot_download, upload_file
from PIL import Image as PILImage
from tqdm import tqdm


_SOURCE = "KeisukeImoto/MIAO"

_IMAGE_RE = re.compile(
    r"^image/illustrator(?P<ill>\d+)/(?P<label>.+)_set(?P<set>\d+)_"
    r"(?P<fsd>\d+)_illustrator\d+\.png$"
)

_AUDIO_RE = re.compile(r"^audio/set(?P<set>\d+)/(?P<fsd>\d+)\.wav$")


def _resize_rgb(src: Path, dst: Path, max_side: int) -> None:
    """Resize an image while preserving its aspect ratio."""
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        return

    with PILImage.open(src) as im:
        rgba = im.convert("RGBA")
        background = PILImage.new("RGBA", rgba.size, "white")
        im = PILImage.alpha_composite(background, rgba).convert("RGB")
        width, height = im.size

        scale = min(1.0, max_side / max(width, height))

        if scale < 1.0:
            im = im.resize(
                (
                    max(1, int(width * scale)),
                    max(1, int(height * scale)),
                ),
                PILImage.Resampling.LANCZOS,
            )

        im.save(dst, format="JPEG", quality=90)


def _audio_content_hash(path: Path) -> str:
    """Hash decoded PCM frames and their interpretation, ignoring WAV headers."""
    digest = hashlib.sha256()
    with wave.open(str(path), "rb") as audio_file:
        params = audio_file.getparams()
        digest.update(
            f"{params.nchannels}:{params.sampwidth}:{params.framerate}:"
            f"{params.comptype}".encode()
        )
        while frames := audio_file.readframes(8192):
            digest.update(frames)
    return digest.hexdigest()


def _index_pairs(root: Path) -> dict[str, list[dict]]:
    """Build label -> unique image/audio examples.

    Each audio recording is used at most once.
    If multiple illustrations correspond to the same audio,
    select one deterministically.
    """

    audio_by_key: dict[tuple[str, str], Path] = {}

    for path in sorted((root / "audio").rglob("*.wav")):
        rel = path.relative_to(root).as_posix()
        match = _AUDIO_RE.match(rel)

        if not match:
            raise SystemExit(f"Unexpected audio path: {rel}")

        key = (match.group("set"), match.group("fsd"))

        if key in audio_by_key:
            raise SystemExit(f"Duplicate audio pair key: {key}")

        audio_by_key[key] = path

    # Collect all images associated with each audio recording.
    images_by_audio: dict[tuple[str, str], list[tuple[str, Path]]] = defaultdict(list)

    for path in sorted((root / "image").rglob("*.png")):
        rel = path.relative_to(root).as_posix()
        match = _IMAGE_RE.match(rel)

        if not match:
            raise SystemExit(f"Unexpected image path: {rel}")

        label = match.group("label")
        key = (match.group("set"), match.group("fsd"))

        if key not in audio_by_key:
            raise SystemExit(f"No matching audio for image {rel}")

        images_by_audio[key].append((label, path))

    examples_by_label: dict[str, list[dict]] = defaultdict(list)

    # One illustration per unique audio recording. Some source WAVs are repeated
    # under different keys, so compare file contents rather than just paths.
    seen_audio_hashes: dict[str, tuple[str, str]] = {}
    for key, audio_path in sorted(audio_by_key.items()):
        candidates = images_by_audio.get(key, [])

        if not candidates:
            raise SystemExit(f"No illustration for audio {key}")

        labels = {label for label, _ in candidates}

        if len(labels) != 1:
            raise SystemExit(f"Conflicting labels for audio {key}: {labels}")

        label = next(iter(labels))

        audio_hash = _audio_content_hash(audio_path)
        if audio_hash in seen_audio_hashes:
            previous_label, previous_path = seen_audio_hashes[audio_hash]
            if previous_label != label:
                raise SystemExit(
                    f"Duplicate audio has conflicting labels: {previous_path} "
                    f"({previous_label}) and {audio_path} ({label})"
                )
            print(f"Skipping duplicate audio {audio_path} (same as {previous_path})")
            continue
        seen_audio_hashes[audio_hash] = (label, str(audio_path))

        # Deterministic selection: first sorted illustration.
        _, image_path = candidates[0]

        examples_by_label[label].append(
            {
                "id": f"miao-{key[0]}-{key[1]}-{image_path.stem}",
                "image_path": image_path,
                "audio_path": audio_path,
                "label": label,
            }
        )

    if not examples_by_label:
        raise SystemExit("No image/audio pairs found.")

    # Verify class coverage.
    for label, examples in examples_by_label.items():
        if len(examples) < 2:
            raise SystemExit(f"Class {label!r} has only {len(examples)} examples.")

    # Verify audio uniqueness before creating the dataset.
    audio_paths = [
        example["audio_path"].resolve()
        for examples in examples_by_label.values()
        for example in examples
    ]

    assert len(audio_paths) == len(set(audio_paths)), "Duplicate audio paths found!"

    print(f"Unique pairs={len(audio_paths)}, classes={len(examples_by_label)}")

    return dict(examples_by_label)


def _stratified_sample(
    examples_by_label: dict[str, list[dict]],
    *,
    max_per_class: int,
    seed: int,
) -> list[dict]:
    """Sample examples while preserving class balance."""

    rng = random.Random(seed)
    selected = []

    for label in sorted(examples_by_label):
        examples = list(examples_by_label[label])
        rng.shuffle(examples)

        if max_per_class > 0:
            examples = examples[:max_per_class]

        selected.extend(examples)

    rng.shuffle(selected)
    return selected


def _build_dataset(
    examples: list[dict],
    labels: list[str],
    img_cache: Path,
    max_side: int,
) -> Dataset:
    """Create the multimodal Hugging Face dataset."""

    label_to_id = {label: index for index, label in enumerate(labels)}

    image_paths = []
    audio_paths = []

    for example in tqdm(examples, desc="Preparing image/audio pairs"):
        iid = example["id"]
        dst = img_cache / f"{iid}.jpg"

        _resize_rgb(
            example["image_path"],
            dst,
            max_side,
        )

        image_paths.append(str(dst))
        audio_paths.append(str(example["audio_path"]))

    data = {
        "id": [example["id"] for example in examples],
        "image": image_paths,
        "audio": audio_paths,
        "label": [label_to_id[example["label"]] for example in examples],
    }

    features = Features(
        {
            "id": Value("string"),
            "image": Image(),
            "audio": Audio(),
            "label": ClassLabel(names=labels),
        }
    )

    return Dataset.from_dict(data, features=features)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo-id",
        default="mteb/MIAO-IA2C",
    )

    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/miao_ia2c"),
    )

    parser.add_argument(
        "--max-side",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Maximum examples per class (0 = all examples).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--push",
        action="store_true",
    )

    args = parser.parse_args()

    if args.max_side <= 0:
        raise SystemExit("--max-side must be positive")

    if args.max_per_class < 0:
        raise SystemExit("--max-per-class cannot be negative")

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {_SOURCE}...")

    src = Path(
        snapshot_download(
            _SOURCE,
            repo_type="dataset",
            local_dir=work / "source",
        )
    )

    examples_by_label = _index_pairs(src)
    labels = sorted(examples_by_label)

    print(
        f"Classes={len(labels)} "
        f"paired_examples="
        f"{sum(len(v) for v in examples_by_label.values())}"
    )

    for label in labels:
        print(f"  {label}: {len(examples_by_label[label])}")

    examples = _stratified_sample(
        examples_by_label,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    print(f"\nSelected {len(examples)} examples across {len(labels)} classes.")

    dataset = _build_dataset(
        examples=examples,
        labels=labels,
        img_cache=work / "images_jpg",
        max_side=args.max_side,
    )

    dataset_dict = DatasetDict(
        {
            "test": dataset,
        }
    )

    print("\nDataset statistics:")
    print(dataset_dict)

    token = None

    if args.push:
        token = os.environ.get("HF_TOKEN")

        if not token:
            raise SystemExit("Set HF_TOKEN to push.")

        create_repo(
            args.repo_id,
            repo_type="dataset",
            token=token,
            exist_ok=True,
        )

        dataset_commit = dataset_dict.push_to_hub(
            args.repo_id,
            token=token,
        )
        license_commit = upload_file(
            path_or_fileobj=str(src / "LICENSE"),
            path_in_repo="LICENSE",
            repo_id=args.repo_id,
            repo_type="dataset",
            token=token,
            commit_message="Include source dataset license and image notice",
        )

        print(
            f"\nPushed {args.repo_id} with source license at revision "
            f"{license_commit.oid} (dataset commit: {dataset_commit.oid})"
        )

    else:
        out = work / "mteb_export"
        out.mkdir(parents=True, exist_ok=True)

        dataset_dict.save_to_disk(out)
        shutil.copyfile(src / "LICENSE", out / "LICENSE")

        print(f"\nSaved dataset and source license to {out}")

    if args.push:
        print(
            "Pin the resulting Hub commit SHA in "
            "MIAOImageAudioClassification TaskMetadata."
        )


if __name__ == "__main__":
    main()
