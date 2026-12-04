
#!/usr/bin/env python3
"""Build a compact, self-contained MUSE-VA classification dataset for MTEB.

Features:
- Stratified sampling across the complete source test split.
- Two-pass processing: inspect labels first, extract media only for selected rows.
- Resize images and preserve original audio.
- Convert WAV PCM_16 audio to lossless FLAC.
- Preserve audio duration, sample rate and channels.
- Embed image/audio bytes in the published Parquet file.
- Publish exactly one Parquet shard.
- Keep the existing CLI interface.

Usage:
    export HF_TOKEN=...

    uv run python scripts/data/muse_va_classification/create_data.py \
        --repo-id mteb/MUSE-VA-classification \
        --work-dir /tmp/muse_va_cls_mteb \
        --push
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import io
import os
from pathlib import Path
import random
import shutil

import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, Image
from huggingface_hub import create_repo, snapshot_download
from PIL import Image as PILImage
from tqdm import tqdm


_SOURCE = "jiahaomei/MUSE-VA"


def _audio_ext(path_hint: str | None) -> str:
    if path_hint:
        suffix = Path(path_hint).suffix.lower()
        if suffix in {
            ".wav", ".flac", ".mp3", ".ogg",
            ".opus", ".m4a",
        }:
            return suffix
    return ".wav"


def _extract_struct_bytes(cell) -> tuple[bytes, str | None]:
    if cell is None:
        raise ValueError("Empty media cell")

    if hasattr(cell, "as_py"):
        cell = cell.as_py()

    if isinstance(cell, dict):
        raw = cell.get("bytes")
        path_hint = cell.get("path")

        if raw is None and path_hint and Path(path_hint).is_file():
            return Path(path_hint).read_bytes(), path_hint

        if raw is None:
            raise ValueError(
                f"Media struct missing bytes: keys={list(cell)}"
            )

        return raw, path_hint

    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell), None

    raise TypeError(
        f"Unsupported media cell type: {type(cell)!r}"
    )


def _convert_wav_to_flac(
    raw: bytes,
    path_hint: str | None,
) -> tuple[bytes, str]:
    """
    Convert WAV PCM_16 to lossless FLAC.

    Keeps the original:
    - sample rate
    - number of channels
    - duration
    - PCM_16 sample values

    Other formats and WAV subtypes are left unchanged.
    """
    extension = _audio_ext(path_hint)

    if extension != ".wav":
        return raw, extension

    info = sf.info(io.BytesIO(raw))

    if info.format.upper() != "WAV" or info.subtype != "PCM_16":
        print(
            f"Keeping original audio: format={info.format}, "
            f"subtype={info.subtype}"
        )
        return raw, extension

    audio, sample_rate = sf.read(
        io.BytesIO(raw),
        dtype="int16",
        always_2d=True,
    )

    output = io.BytesIO()

    sf.write(
        output,
        audio,
        sample_rate,
        format="FLAC",
        subtype="PCM_16",
    )

    return output.getvalue(), ".flac"


def _save_resized_jpeg(
    raw: bytes,
    dst: Path,
    *,
    max_side: int,
    quality: int,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    with PILImage.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")

        width, height = im.size
        scale = min(1.0, max_side / max(width, height))

        if scale < 1.0:
            im = im.resize(
                (
                    max(1, round(width * scale)),
                    max(1, round(height * scale)),
                ),
                PILImage.Resampling.LANCZOS,
            )

        im.save(
            dst,
            format="JPEG",
            quality=quality,
            optimize=True,
        )


def _select_rows(
    parquet_files: list[Path],
    *,
    label_col: str,
    min_per_class: int,
    max_per_class: int,
    seed: int,
) -> dict[int, set[int]]:
    """Select source row indices without reading any media columns."""

    by_label: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for file_idx, path in enumerate(
        tqdm(parquet_files, desc="Scanning labels")
    ):
        parquet = pq.ParquetFile(path)

        # Only read the small label column, not audio/image payloads.
        labels = parquet.read(columns=[label_col]).column(label_col)

        for row_idx, scalar in enumerate(labels):
            label = scalar.as_py()

            if label is not None:
                by_label[str(label)].append((file_idx, row_idx))

    rng = random.Random(seed)
    selected: dict[int, set[int]] = defaultdict(set)

    for label in sorted(by_label):
        rows = by_label[label]

        if len(rows) < min_per_class:
            print(
                f"Skipping class {label!r}: "
                f"{len(rows)} examples < {min_per_class}"
            )
            continue

        if max_per_class > 0 and len(rows) > max_per_class:
            rows = rng.sample(rows, max_per_class)

        for file_idx, row_idx in rows:
            selected[file_idx].add(row_idx)

    total = sum(len(rows) for rows in selected.values())

    print(
        f"Selected {total} examples across "
        f"{sum(bool(rows) for rows in selected.values())} source shards"
    )

    return selected


def _extract_selected_media(
    parquet_files: list[Path],
    selected: dict[int, set[int]],
    *,
    work_dir: Path,
    label_col: str,
    max_side: int,
    jpeg_quality: int,
) -> Dataset:
    """Extract media only from row groups containing selected examples."""

    audio_dir = work_dir / "media" / "audio"
    image_dir = work_dir / "media" / "image"

    # Remove old extracted files so previous runs cannot leave stale media.
    if audio_dir.exists():
        shutil.rmtree(audio_dir)

    if image_dir.exists():
        shutil.rmtree(image_dir)

    audio_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    image_paths: list[str] = []
    audio_paths: list[str] = []
    labels: list[str] = []

    sample_idx = 0
    original_audio_bytes = 0
    compressed_audio_bytes = 0
    converted_count = 0

    for file_idx, path in enumerate(
        tqdm(parquet_files, desc="Extracting selected media")
    ):
        wanted = selected.get(file_idx)

        if not wanted:
            continue

        parquet = pq.ParquetFile(path)

        row_start = 0

        for rg_idx in range(parquet.num_row_groups):
            rg_rows = parquet.metadata.row_group(rg_idx).num_rows
            row_end = row_start + rg_rows

            # Avoid reading media from irrelevant row groups.
            local_indices = [
                idx - row_start
                for idx in wanted
                if row_start <= idx < row_end
            ]

            if not local_indices:
                row_start = row_end
                continue

            table = parquet.read_row_group(
                rg_idx,
                columns=["id", "audio", "image", label_col],
            )

            ids = table.column("id")
            audios = table.column("audio")
            images = table.column("image")
            col_labels = table.column(label_col)

            for local_idx in sorted(local_indices):
                rid = ids[local_idx].as_py()

                label = col_labels[local_idx].as_py()
                if label is None:
                    continue

                audio_bytes, audio_hint = _extract_struct_bytes(
                    audios[local_idx]
                )
                image_bytes, _ = _extract_struct_bytes(
                    images[local_idx]
                )

                # Convert PCM_16 WAV to lossless FLAC.
                original_size = len(audio_bytes)

                audio_bytes, extension = _convert_wav_to_flac(
                    audio_bytes,
                    audio_hint,
                )

                original_audio_bytes += original_size
                compressed_audio_bytes += len(audio_bytes)

                if extension == ".flac":
                    converted_count += 1

                filename = f"{sample_idx:06d}"

                audio_path = (
                    audio_dir
                    / f"audio-{filename}{extension}"
                )
                image_path = image_dir / f"image-{filename}.jpg"

                audio_path.write_bytes(audio_bytes)

                _save_resized_jpeg(
                    image_bytes,
                    image_path,
                    max_side=max_side,
                    quality=jpeg_quality,
                )

                audio_paths.append(str(audio_path))
                image_paths.append(str(image_path))
                labels.append(str(label))

                sample_idx += 1

            row_start = row_end

    print(f"Extracted {len(labels)} media pairs")
    print(f"Converted WAV PCM_16 files to FLAC: {converted_count}")

    print(
        f"Original audio size: "
        f"{original_audio_bytes / 1024**3:.2f} GB"
    )
    print(
        f"Stored audio size: "
        f"{compressed_audio_bytes / 1024**3:.2f} GB"
    )

    if original_audio_bytes:
        reduction = (
            1 - compressed_audio_bytes / original_audio_bytes
        ) * 100
        print(f"Audio size reduction: {reduction:.1f}%")

    if not labels:
        raise RuntimeError("No examples were extracted")

    ds = Dataset.from_dict(
        {
            "image": image_paths,
            "audio": audio_paths,
            "label": labels,
        }
    )

    # The paths are local during construction. When publishing,
    # embed_external_files=True converts them into embedded media bytes.
    ds = ds.cast_column("image", Image())
    ds = ds.cast_column("audio", Audio())

    return ds


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo-id",
        default="mteb/MUSE-VA-classification",
    )
    parser.add_argument("--label-col", default="emotion")
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/muse_va_cls_mteb"),
    )
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--jpeg-quality", type=int, default=85)

    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--push", action="store_true")

    args = parser.parse_args()

    if args.min_per_class < 0:
        parser.error("--min-per-class must be >= 0")

    if args.max_per_class < 0:
        parser.error("--max-per-class must be >= 0")

    if args.max_side <= 0:
        parser.error("--max-side must be > 0")

    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)

    source_dir = work / "source"
    data_dir = source_dir / "data"

    # ---------------------------------------------------------
    # 1. Download source Parquet files.
    # ---------------------------------------------------------

    if not args.skip_download:
        snapshot_download(
            _SOURCE,
            repo_type="dataset",
            local_dir=source_dir,
            allow_patterns=[
                "data/test-*",
                "README.md",
                ".gitattributes",
            ],
        )

    parquet_files = sorted(data_dir.glob("test-*.parquet"))

    if not parquet_files:
        raise SystemExit(
            f"No test Parquet files found under {data_dir}"
        )

    print(f"Found {len(parquet_files)} source shards")

    # ---------------------------------------------------------
    # 2. Scan labels and choose stratified sample.
    #    No image/audio payloads are read in this pass.
    # ---------------------------------------------------------

    selected = _select_rows(
        parquet_files,
        label_col=args.label_col,
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    # ---------------------------------------------------------
    # 3. Extract selected audio and image examples.
    # ---------------------------------------------------------

    ds = _extract_selected_media(
        parquet_files,
        selected,
        work_dir=work,
        label_col=args.label_col,
        max_side=args.max_side,
        jpeg_quality=args.jpeg_quality,
    )

    print(
        f"Prepared {len(ds)} examples across "
        f"{len(set(ds['label']))} classes"
    )

    print("Class distribution:")
    counts: dict[str, int] = defaultdict(int)

    for label in ds["label"]:
        counts[label] += 1

    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")

    # ---------------------------------------------------------
    # 4. Publish one self-contained Parquet shard.
    # ---------------------------------------------------------

    if args.push:
        token = os.environ.get("HF_TOKEN")

        if not token:
            raise SystemExit("Set HF_TOKEN to push")

        create_repo(
            args.repo_id,
            repo_type="dataset",
            token=token,
            exist_ok=True,
        )

        DatasetDict({"test": ds}).push_to_hub(
            args.repo_id,
            token=token,
            num_shards={"test": 1},
            embed_external_files=True,
            commit_message="Publish compact MUSE-VA classification dataset",
        )

        print(f"Published {args.repo_id}")
        print("Expected layout: data/test-00000-of-00001.parquet")

    else:
        # Export a directly usable single Parquet file locally.
        out = work / "mteb_export"
        out.mkdir(parents=True, exist_ok=True)

        parquet_out = out / "test-00000-of-00001.parquet"

        ds.to_parquet(parquet_out)

        print(f"Saved compact Parquet dataset to {parquet_out}")
        print(f"File size: {parquet_out.stat().st_size / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()
