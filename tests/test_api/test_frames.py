"""Tests for the leaderboard disk cache in `mteb.api.frames`."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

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


def test_atomic_write_uses_independent_temporary_files_for_concurrent_writers(
    tmp_path,
) -> None:
    target = tmp_path / "manifest.json"
    target.write_text("previous", encoding="utf-8")
    first_frame = _frame("m1", "first", 0.1)
    second_frame = _frame("m2", "second", 0.9)
    first_ready = Event()
    second_finished = Event()

    def write_first(path: Path) -> None:
        first_frame.write_parquet(path)
        first_ready.set()
        assert second_finished.wait(timeout=5)

    def write_second(path: Path) -> None:
        assert first_ready.wait(timeout=5)
        second_frame.write_parquet(path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(frames._atomic_write, target, write_first)
        assert first_ready.wait(timeout=5)
        assert target.read_text(encoding="utf-8") == "previous"
        second = pool.submit(frames._atomic_write, target, write_second)
        second.result(timeout=10)
        second_finished.set()
        first.result(timeout=10)

    assert pl.read_parquet(target).equals(first_frame)
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_write_does_not_expose_a_new_target_while_it_is_incomplete(
    tmp_path,
) -> None:
    target = tmp_path / "manifest.json"
    partial_write_ready = Event()
    finish_write = Event()

    def write_in_parts(path: Path) -> None:
        assert path.parent == target.parent
        with path.open("w", encoding="utf-8") as file:
            file.write("partial")
            partial_write_ready.set()
            assert finish_write.wait(timeout=5)
            file.write("-complete")

    with ThreadPoolExecutor(max_workers=1) as pool:
        write = pool.submit(frames._atomic_write, target, write_in_parts)
        assert partial_write_ready.wait(timeout=5)
        assert not target.exists()
        finish_write.set()
        write.result(timeout=10)

    assert target.read_text(encoding="utf-8") == "partial-complete"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("previous_content", [None, "previous"])
def test_atomic_write_failure_preserves_target_and_cleans_temporary_file(
    tmp_path, previous_content
) -> None:
    target = tmp_path / "manifest.json"
    if previous_content is not None:
        target.write_text(previous_content, encoding="utf-8")

    def fail_after_partial_write(path: Path) -> None:
        path.write_text("partial", encoding="utf-8")
        raise OSError("simulated write failure")

    with pytest.raises(OSError, match="simulated write failure"):
        frames._atomic_write(target, fail_after_partial_write)

    assert target.exists() is (previous_content is not None)
    if previous_content is not None:
        assert target.read_text(encoding="utf-8") == previous_content
    assert list(tmp_path.iterdir()) == ([target] if target.exists() else [])


def test_atomic_write_cleans_temporary_file_when_replace_fails(
    tmp_path, monkeypatch
) -> None:
    target = tmp_path / "manifest.json"
    target.write_text("previous", encoding="utf-8")

    def fail_replace(self: Path, destination: Path) -> Path:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(type(target), "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        frames._atomic_write(
            target, lambda path: path.write_text("replacement", encoding="utf-8")
        )

    assert target.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_write_does_not_reuse_a_leftover_shared_temp_file(tmp_path) -> None:
    target = tmp_path / "manifest.json"
    leftover = tmp_path / "manifest.json.tmp"
    leftover.write_text("interrupted write", encoding="utf-8")

    frames._atomic_write(
        target, lambda path: path.write_text("complete", encoding="utf-8")
    )

    assert target.read_text(encoding="utf-8") == "complete"
    assert leftover.read_text(encoding="utf-8") == "interrupted write"
    assert set(tmp_path.iterdir()) == {target, leftover}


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
