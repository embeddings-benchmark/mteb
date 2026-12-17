"""Tests for the leaderboard disk cache in `mteb.api.frames`."""

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

pytest.importorskip("fastapi", reason="api dependencies are not installed")

from mteb.api import frames


def _frame(model: str, task: str, score: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_name": [model],
            "task_name": [task],
            "split": ["test"],
            "subset": ["default"],
            "score": [score],
        }
    )


def test_write_disk_cache_accepts_a_generator(tmp_path, monkeypatch) -> None:
    """`_write_disk_cache`'s `shards` streams from a generator the same as from a dict.

    Regression test for the leaderboard-bake OOM fix: populating the disk cache must not
    require materializing every per-benchmark frame in memory at once (see
    `BenchmarkResults._iter_benchmark_splits`), so `_write_disk_cache` consumes `shards`
    one at a time instead of requiring a dict.
    """
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)

    unified = _frame("m1", "t1", 0.5)
    shards = {"benchA": _frame("m1", "t1", 0.5), "benchB": _frame("m2", "t2", 0.7)}

    def shard_generator():
        yield from shards.items()

    frames._write_disk_cache("mteb/results", "sha1", shard_generator(), unified)

    loaded, read_unified = frames._read_disk_cache("mteb/results", "sha1")
    assert read_unified.equals(unified)
    assert set(loaded) == {"benchA", "benchB"}
    assert loaded["benchA"].equals(shards["benchA"])
    assert loaded["benchB"].equals(shards["benchB"])


def test_write_disk_cache_skips_empty_frames(tmp_path, monkeypatch) -> None:
    """An empty per-benchmark frame isn't written -- it's cheap to recreate on read."""
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)

    unified = _frame("m1", "t1", 0.5)
    empty = _frame("m1", "t1", 0.5).clear()
    frames._write_disk_cache("mteb/results", None, iter([("benchA", empty)]), unified)

    loaded, _ = frames._read_disk_cache("mteb/results", None)
    assert loaded == {}


def test_write_disk_cache_round_trips_unicode_benchmark_names(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    benchmark_name = "custom/हिंदी benchmark"
    frame = _frame("m", "task", 0.5)

    frames._write_disk_cache("mteb/results", "sha1", [(benchmark_name, frame)], frame)

    loaded, _ = frames._read_disk_cache("mteb/results", "sha1")
    assert set(loaded) == {benchmark_name}
    assert loaded[benchmark_name].equals(frame)


def test_write_disk_cache_stale_shard_is_removed(tmp_path, monkeypatch) -> None:
    """A benchmark present in an older write but absent from a newer one is cleaned up."""
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)

    unified = _frame("m1", "t1", 0.5)
    frames._write_disk_cache(
        "mteb/results", "sha1", iter([("benchA", _frame("m1", "t1", 0.5))]), unified
    )
    frames._write_disk_cache("mteb/results", "sha2", iter([]), unified)

    loaded, _ = frames._read_disk_cache("mteb/results", "sha2")
    assert loaded == {}


def test_read_disk_cache_ignores_stale_shards_after_interrupted_cleanup(
    tmp_path, monkeypatch
) -> None:
    """A committed manifest must define the shard set even if cleanup was interrupted."""
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    old_frame = _frame("m", "old-task", 0.1)
    new_frame = _frame("m", "new-task", 0.9)
    frames._write_disk_cache("mteb/results", "sha1", [("old", old_frame)], old_frame)

    unlink = type(tmp_path).unlink

    def fail_stale_unlink(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.name == "old.parquet":
            raise OSError("simulated interruption before stale shard cleanup")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(type(tmp_path), "unlink", fail_stale_unlink)
    frames._write_disk_cache("mteb/results", "sha2", [("new", new_frame)], new_frame)
    monkeypatch.setattr(type(tmp_path), "unlink", unlink)

    loaded, unified = frames._read_disk_cache("mteb/results", "sha2")

    assert set(loaded) == {"new"}
    assert loaded["new"].equals(new_frame)
    assert unified.equals(new_frame)


@pytest.mark.parametrize(
    "shards",
    [
        None,
        "bench.parquet",
        [None],
        ["../outside.parquet"],
        [r"..\outside.parquet"],
        [frames._UNIFIED_FILE],
    ],
)
def test_read_disk_cache_rejects_invalid_shard_inventory(
    tmp_path, monkeypatch, shards
) -> None:
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    unified = _frame("m", "task", 0.5)
    unified.write_parquet(tmp_path / frames._UNIFIED_FILE)
    (tmp_path / frames._MANIFEST_FILE).write_text(
        json.dumps(
            {
                "repo_id": "mteb/results",
                "sha": "sha1",
                "schema_version": frames._CACHE_SCHEMA_VERSION,
                "shards": shards,
            }
        ),
        encoding="utf-8",
    )

    assert frames._read_disk_cache("mteb/results", "sha1") is None


@pytest.mark.parametrize("contents", ["[]", "null", '"manifest"'])
def test_read_disk_cache_rejects_manifest_with_non_object_json(
    tmp_path, monkeypatch, contents
) -> None:
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    (tmp_path / frames._MANIFEST_FILE).write_text(contents, encoding="utf-8")

    assert frames._read_disk_cache("mteb/results", "sha1") is None


def test_read_disk_cache_rejects_previous_manifest_schema(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    (tmp_path / frames._MANIFEST_FILE).write_text(
        json.dumps({"repo_id": "mteb/results", "sha": "sha1", "schema_version": 6}),
        encoding="utf-8",
    )

    assert frames._read_disk_cache("mteb/results", "sha1") is None


def test_read_disk_cache_rebuilds_when_a_manifest_shard_is_missing(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    unified = _frame("m", "task", 0.5)
    frames._write_disk_cache("mteb/results", "sha1", [("bench", unified)], unified)
    (tmp_path / "bench.parquet").unlink()

    assert frames._read_disk_cache("mteb/results", "sha1") is None


def test_read_disk_cache_rebuilds_when_a_manifest_shard_is_corrupt(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(frames, "_disk_cache_dir", lambda: tmp_path)
    unified = _frame("m", "task", 0.5)
    frames._write_disk_cache("mteb/results", "sha1", [("bench", unified)], unified)
    (tmp_path / "bench.parquet").write_bytes(b"not a parquet file")

    assert frames._read_disk_cache("mteb/results", "sha1") is None
