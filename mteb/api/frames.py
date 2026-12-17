"""Long-results polars frames — process-wide, loaded once."""

from __future__ import annotations

import functools
import json
import logging
from pathlib import PurePath, PureWindowsPath
from typing import TYPE_CHECKING, cast
from urllib.parse import quote, unquote

import polars as pl
from datasets import load_dataset
from huggingface_hub import HfApi

import mteb
from mteb.api._errors import FRAME_LOAD_ERRORS
from mteb.api.settings import get_settings
from mteb.benchmarks._create_table import _EXPERIMENT_ID_COL, _ensure_experiment_id
from mteb.cache.result_cache import ResultCache
from mteb.results.benchmark_results import BenchmarkResults

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

logger = logging.getLogger(__name__)


@functools.cache
def get_cache() -> ResultCache:
    """Return the process-wide :class:`ResultCache`."""
    return ResultCache()


# Bump when the on-disk parquet schema changes so old caches are rebuilt.
# v3: model_meta's model_type/embed_dim/output_dtypes folded into the
# `experiments` struct column (no more separate `model_meta` column).
# v4: preserve the stored experiment ID even when experiment kwargs are absent.
# v5: the unified task frame retains separate rows per experiment.
# v6: keep the experiment kwargs in the unified frame for task-detail responses.
# v7: record the expected per-benchmark shard files in the manifest.
_CACHE_SCHEMA_VERSION = 7

_UNIFIED_SCHEMA = {
    "model_name": pl.Utf8,
    "task_name": pl.Utf8,
    "split": pl.Utf8,
    "subset": pl.Utf8,
    "score": pl.Float64,
    _EXPERIMENT_ID_COL: pl.Utf8,
}


def _dedupe_unified(combined: pl.DataFrame) -> pl.DataFrame:
    """One row per (model, experiment, task, split, subset) with max score across duplicate revisions."""
    if combined.is_empty():
        return pl.DataFrame(schema=_UNIFIED_SCHEMA)
    aggregates = [pl.col("score").max()]
    if "experiments" in combined.columns:
        aggregates.append(pl.col("experiments").drop_nulls().first())
    key_cols = ["model_name", _EXPERIMENT_ID_COL, "task_name", "split", "subset"]
    return (
        _ensure_experiment_id(combined)
        .lazy()
        .drop_nulls("score")
        # Grouping on raw String keys lets polars' parallel hashing blow up
        # memory; Categorical avoids it.
        .with_columns(pl.col(c).cast(pl.Categorical) for c in key_cols)
        .group_by(key_cols)
        .agg(aggregates)
        .with_columns(pl.col(c).cast(pl.String) for c in key_cols)
        .collect(engine="streaming")
    )


_DEFAULT_CONFIG = "default"


def _load_default_from_hub(repo_id: str) -> pl.DataFrame | None:
    """Fetch the ``default`` HF config (all-results dump) via direct parquet read.

    Reads with polars rather than ``datasets.load_dataset`` so a stale README
    ``dataset_info`` block doesn't fail the cast. Falls back to load_dataset.
    """
    try:
        return pl.read_parquet(f"hf://datasets/{repo_id}/data/train-*.parquet")
    except FRAME_LOAD_ERRORS as exc:
        logger.warning(
            "Hub load failed for %s: %s: %s", repo_id, type(exc).__name__, exc
        )
    # Fallback is slower; logged so we notice if direct-parquet keeps missing.
    logger.info(
        "Falling back to datasets.load_dataset for %s/%s", repo_id, _DEFAULT_CONFIG
    )
    try:
        return cast(
            "pl.DataFrame",
            load_dataset(repo_id, name=_DEFAULT_CONFIG, split="train").to_polars(),
        )
    except FRAME_LOAD_ERRORS as exc:
        logger.warning(
            "Hub fallback also failed for %s/%s: %s: %s",
            repo_id,
            _DEFAULT_CONFIG,
            type(exc).__name__,
            exc,
        )
        return None


_UNIFIED_FILE = "_unified.parquet"
_MANIFEST_FILE = "manifest.json"


def _disk_cache_dir() -> Path:
    """Disk-cache dir under the shared :class:`ResultCache` root.

    Files: ``manifest.json`` + ``_unified.parquet`` + one ``<urlsafe>.parquet``
    per benchmark with rows.
    """
    return get_cache().cache_path / "leaderboard"


def _hf_dataset_sha(repo_id: str) -> str | None:
    """Commit-SHA lookup for the HF dataset; ``None`` on failure (offline/auth)."""
    try:
        info = HfApi().dataset_info(repo_id, timeout=5)
        return cast("str", info.sha)
    except Exception as exc:
        logger.info(
            "Could not fetch HF sha for %s (%s); will trust on-disk cache if present.",
            repo_id,
            type(exc).__name__,
        )
        return None


def _read_disk_cache(  # noqa: PLR0911
    repo_id: str, current_sha: str | None
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame] | None:
    """Return ``(per_benchmark_frames, unified)`` from disk cache, or ``None`` on miss.

    Trusts the cache when ``current_sha is None`` so offline restarts boot fast.
    """
    cache_dir = _disk_cache_dir()
    manifest_path = cache_dir / _MANIFEST_FILE
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("disk cache manifest unreadable (%s); rebuilding", exc)
        return None
    if not isinstance(manifest, dict):
        logger.warning("disk cache manifest has an invalid shape; rebuilding")
        return None
    if manifest.get("repo_id") != repo_id:
        logger.info("disk cache repo_id mismatch; rebuilding")
        return None
    if manifest.get("schema_version") != _CACHE_SCHEMA_VERSION:
        logger.info("disk cache schema version mismatch; rebuilding")
        return None
    if current_sha is not None and manifest.get("sha") != current_sha:
        logger.info("disk cache SHA mismatch (HF dataset updated); rebuilding")
        return None
    shard_names = manifest.get("shards")
    if not isinstance(shard_names, list) or any(
        not isinstance(name, str)
        or PurePath(name).name != name
        or PureWindowsPath(name).name != name
        or not name.endswith(".parquet")
        or name == _UNIFIED_FILE
        for name in shard_names
    ):
        logger.warning("disk cache shard list is invalid; rebuilding")
        return None
    unified_path = cache_dir / _UNIFIED_FILE
    if not unified_path.exists():
        logger.warning("disk cache unified frame missing; rebuilding")
        return None

    try:
        unified = pl.read_parquet(unified_path)
        loaded: dict[str, pl.DataFrame] = {}
        for shard_name in shard_names:
            parquet_path = cache_dir / shard_name
            if not parquet_path.is_file():
                logger.warning("disk cache shard missing (%s); rebuilding", shard_name)
                return None
            bench_name = unquote(parquet_path.stem)
            loaded[bench_name] = pl.read_parquet(parquet_path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        logger.warning("disk cache read failed (%s); rebuilding", exc)
        return None

    return loaded, unified


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    """Call ``write(tmp_path)`` to produce the content, then move it to ``path``.

    So a reader of ``path`` never sees a half-written file, and a crash mid-write
    never leaves one there either. ``write`` is e.g. ``df.write_parquet`` or
    ``lambda p: p.write_text(...)`` -- anything that writes its content to the
    path it's given.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    write(tmp_path)
    tmp_path.replace(path)


def _finalize_disk_cache(
    repo_id: str, sha: str | None, unified: pl.DataFrame, keep: set[str]
) -> None:
    """Write the unified frame and the manifest, and delete any stale per-benchmark file.

    "Stale" means not in ``keep``: a benchmark since removed, or one left over from
    a run that was interrupted before finishing. The manifest is written only after
    everything in ``keep`` is in place, and `_read_disk_cache` won't trust a cache
    without one -- so a reader never sees a cache that's only partly written.
    """
    cache_dir = _disk_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    keep |= {_UNIFIED_FILE}
    _atomic_write(cache_dir / _UNIFIED_FILE, unified.write_parquet)

    manifest_body = json.dumps(
        {
            "repo_id": repo_id,
            "sha": sha,
            "schema_version": _CACHE_SCHEMA_VERSION,
            "shards": sorted(name for name in keep if name != _UNIFIED_FILE),
        }
    )
    _atomic_write(
        cache_dir / _MANIFEST_FILE,
        lambda p: p.write_text(manifest_body, encoding="utf-8"),
    )

    for p in cache_dir.glob("*.parquet"):
        if p.name not in keep:
            p.unlink(missing_ok=True)


def _write_disk_cache(
    repo_id: str,
    sha: str | None,
    shards: Iterable[tuple[str, pl.DataFrame]],
    unified: pl.DataFrame,
) -> None:
    """Persist split + unified frames so the next restart skips the cold work.

    ``shards`` is consumed one at a time, so it can be a generator -- benchmarks
    overlap heavily, so a dict of all of them at once can need several times
    ``unified``'s memory.
    """
    try:
        cache_dir = _disk_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        keep = set()
        for bench_name, df in shards:
            if df.height == 0:
                continue
            name = f"{quote(bench_name, safe='')}.parquet"
            _atomic_write(cache_dir / name, df.write_parquet)
            keep.add(name)
        _finalize_disk_cache(repo_id, sha, unified, keep)
    except OSError as exc:
        # Failing to write is non-fatal — the in-memory result is still valid.
        logger.warning("disk cache write failed: %s", exc)


def _resolve_disk_cache_target() -> tuple[str | None, str | None]:
    """Resolve which HF repo, if any, backs the disk cache, and its current commit.

    Returns:
        ``(disk_cache_repo, current_sha)``. Both are ``None`` when the disk
        cache is off or no ``cache_repo`` is configured.
    """
    settings = get_settings()
    repo_id = settings.cache_repo
    disk_cache_repo = repo_id if settings.disk_cache and repo_id else None
    current_sha = (
        _hf_dataset_sha(disk_cache_repo)
        if disk_cache_repo and settings.disk_cache_verify
        else None
    )
    return disk_cache_repo, current_sha


def _load_combined(repo_id: str | None) -> pl.DataFrame:
    """Load the combined long frame from the Hub, or rebuild it from the local cache."""
    combined: pl.DataFrame | None = None
    if repo_id:
        combined = _load_default_from_hub(repo_id)
        if combined is not None and not combined.is_empty():
            logger.info(
                "Loaded default config (%d rows) from hub '%s'",
                combined.height,
                repo_id,
            )
        else:
            combined = None

    if combined is None:
        logger.info("Building combined results frame from local ResultCache")
        all_results = get_cache()._load_from_cache(rebuild=True)
        combined = all_results._to_results_df()

    if not combined.is_empty():
        combined = _ensure_experiment_id(combined)
    return combined


def _populate_disk_cache() -> None:
    """Populate the disk cache for the Docker build's one-shot data refresh.

    Doesn't populate the process-wide cache itself; a later
    ``_load_per_benchmark_frames()`` call reads this back from disk.
    """
    disk_cache_repo, current_sha = _resolve_disk_cache_target()
    if disk_cache_repo is None:
        logger.info("DISK_CACHE disabled or no cache_repo configured; nothing to bake")
        return

    combined = _load_combined(disk_cache_repo)
    unified = _dedupe_unified(combined)
    _write_disk_cache(
        disk_cache_repo,
        current_sha,
        BenchmarkResults._iter_benchmark_splits(combined),
        unified,
    )
    logger.info(
        "Baked disk cache: unified=%d rows / %d unique tasks",
        unified.height,
        unified.select(pl.col("task_name").n_unique()).item() if unified.height else 0,
    )


@functools.cache
def _load_per_benchmark_frames() -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    """Return ``(per_benchmark_frames, unified_frame)``, loaded once.

    When ``DISK_CACHE`` is enabled, persists frames under ``ResultCache`` root
    and skips the HF download + split on subsequent restarts. Invalidated via
    the HF dataset commit SHA.
    """
    disk_cache_repo, current_sha = _resolve_disk_cache_target()

    if disk_cache_repo:
        cached = _read_disk_cache(disk_cache_repo, current_sha)
        if cached is not None:
            loaded, unified = cached
            empty = pl.DataFrame(schema=dict(unified.schema))
            for bench in mteb.get_benchmarks():
                loaded.setdefault(bench.name, empty)
            logger.info(
                "Loaded per-benchmark frames from disk cache "
                "(%d benchmarks, unified=%d rows)",
                sum(1 for df in loaded.values() if df.height > 0),
                unified.height,
            )
            return loaded, unified

    combined = _load_combined(get_settings().cache_repo)
    loaded = BenchmarkResults.split_leaderboard_frame(combined)
    empty = pl.DataFrame(schema=dict(combined.schema))
    for bench in mteb.get_benchmarks():
        loaded.setdefault(bench.name, empty)

    unified = _dedupe_unified(combined)
    logger.info(
        "Built unified results frame: %d rows / %d unique tasks",
        unified.height,
        unified.select(pl.col("task_name").n_unique()).item() if unified.height else 0,
    )

    if disk_cache_repo:
        _write_disk_cache(disk_cache_repo, current_sha, loaded.items(), unified)

    return loaded, unified
