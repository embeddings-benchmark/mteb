"""Tests for the leaderboard disk cache in `mteb.api.frames`."""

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
