#!/usr/bin/env python3
"""Package jiahaomei/MUSE-VA into MTEB image+audio classification format.

Downloads only the *test* shards (~625 pairs) of jiahaomei/MUSE-VA, extracts
audio and resized JPEG images along with a discrete target column (default:
`emotion`), applies stratified filtering/capping, and pushes a `test` split.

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

from datasets import Audio, Dataset, DatasetDict, Image
from huggingface_hub import create_repo, snapshot_download
from PIL import Image as PILImage
import pyarrow.parquet as pq
from tqdm import tqdm

_SOURCE = "jiahaomei/MUSE-VA"


def _audio_ext(path_hint: str | None) -> str:
    if path_hint:
        suf = Path(path_hint).suffix.lower()
        if suf in {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}:
            return suf
    return ".wav"


def _save_resized_jpeg(raw: bytes, dst: Path, max_side: int) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with PILImage.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize(
                (int(w * scale), int(h * scale)), PILImage.Resampling.LANCZOS
            )
        im.save(dst, format="JPEG", quality=90)


def _extract_struct_bytes(cell) -> tuple[bytes, str | None]:
    if cell is None:
        raise ValueError("empty media cell")
    if hasattr(cell, "as_py"):
        cell = cell.as_py()
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        path_hint = cell.get("path")
        if raw is None and path_hint and Path(path_hint).is_file():
            return Path(path_hint).read_bytes(), path_hint
        if raw is None:
            raise ValueError(f"media struct missing bytes: keys={list(cell)}")
        return raw, path_hint
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell), None
    raise TypeError(f"unsupported media cell type: {type(cell)!r}")


def _extract_from_parquets(
    parquet_files: list[Path],
    *,
    audio_dir: Path,
    image_dir: Path,
    label_col: str,
    max_side: int,
) -> tuple[list[str], list[str], list[str]]:
    audio_paths: list[str] = []
    image_paths: list[str] = []
    labels: list[str] = []

    audio_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    for pq_path in tqdm(parquet_files, desc="parquet shards"):
        table = pq.read_table(pq_path, columns=["id", "audio", "image", label_col])
        ids = table.column("id")
        audios = table.column("audio")
        images = table.column("image")
        col_labels = table.column(label_col)

        for i in range(table.num_rows):
            label = col_labels[i].as_py()
            if label is None:
                continue
            rid = ids[i].as_py()
            audio_bytes, audio_hint = _extract_struct_bytes(audios[i])
            image_bytes, _ = _extract_struct_bytes(images[i])

            ap = audio_dir / f"aud-{rid}{_audio_ext(audio_hint)}"
            ip = image_dir / f"img-{rid}.jpg"
            if not ap.exists():
                ap.write_bytes(audio_bytes)
            _save_resized_jpeg(image_bytes, ip, max_side)

            audio_paths.append(str(ap))
            image_paths.append(str(ip))
            labels.append(str(label))

        del table

    return image_paths, audio_paths, labels


def stratified_filter_and_sample(
    ds: Dataset,
    *,
    label_col: str,
    min_per_class: int,
    max_per_class: int,
    seed: int,
) -> Dataset:
    rng = random.Random(seed)
    by_label: dict[object, list[int]] = defaultdict(list)
    for idx, label in enumerate(ds[label_col]):
        by_label[label].append(idx)

    selected: list[int] = []
    for label in sorted(by_label, key=str):
        idxs = by_label[label]
        if len(idxs) < min_per_class:
            continue
        if max_per_class > 0 and len(idxs) > max_per_class:
            idxs = rng.sample(idxs, max_per_class)
        selected.extend(idxs)
    selected.sort()
    return ds.select(selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="mteb/MUSE-VA-classification")
    parser.add_argument("--label-col", default="emotion")
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/muse_va_cls_mteb"))
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    work: Path = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    source_dir = work / "source"
    data_dir = source_dir / "data"

    if not args.skip_download:
        snapshot_download(
            _SOURCE,
            repo_type="dataset",
            local_dir=source_dir,
            allow_patterns=["data/test-*", "README.md", ".gitattributes"],
        )
    elif not any(data_dir.glob("test-*.parquet")):
        raise SystemExit(f"--skip-download set but no test shards under {data_dir}/")

    parquet_files = sorted(data_dir.glob("test-*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No test-*.parquet under {data_dir}")

    image_paths, audio_paths, labels = _extract_from_parquets(
        parquet_files,
        audio_dir=work / "media" / "audio",
        image_dir=work / "media" / "image",
        label_col=args.label_col,
        max_side=args.max_side,
    )

    ds = (
        Dataset.from_dict(
            {"image": image_paths, "audio": audio_paths, "label": labels}
        )
        .cast_column("image", Image())
        .cast_column("audio", Audio())
    )
    ds = stratified_filter_and_sample(
        ds,
        label_col="label",
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    print(f"Prepared {len(ds)} rows across {len(set(ds['label']))} classes")

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("Set HF_TOKEN to push")
        create_repo(args.repo_id, repo_type="dataset", token=token, exist_ok=True)
        DatasetDict({"test": ds}).push_to_hub(args.repo_id, token=token)
        print(f"Pushed {args.repo_id}. Pin the commit SHA in TaskMetadata.")
    else:
        out = work / "mteb_export" / "test"
        out.parent.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(out)
        print(f"Saved locally to {out}")


if __name__ == "__main__":
    main()
