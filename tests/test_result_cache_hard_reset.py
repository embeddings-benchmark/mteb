"""Regression proof for download_latest replacing a tracked local result edit."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from mteb.cache.result_cache import ResultCache


def test_download_latest_preserves_tracked_local_result_edit(tmp_path: Path) -> None:
    """Keep an edited tracked cache file when fetching the same remote head."""
    remote = tmp_path / "upstream.git"
    subprocess.run(
        ["git", "init", "--bare", "--initial-branch=main", str(remote)],
        check=True,
        capture_output=True,
    )
    seed = tmp_path / "seed"
    subprocess.run(
        ["git", "clone", str(remote), str(seed)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"], cwd=seed, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed, check=True)
    (seed / "tracked.txt").write_text("remote version\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=seed, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"], cwd=seed, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "push", "origin", "main"], cwd=seed, check=True, capture_output=True
    )

    cache = ResultCache(cache_path=tmp_path / "cache")
    checkout = cache.download_from_remote(remote=str(remote), download_latest=True)
    (checkout / "tracked.txt").write_text("important local edit\n", encoding="utf-8")

    cache.download_from_remote(remote=str(remote), download_latest=True)

    actual = (checkout / "tracked.txt").read_text(encoding="utf-8")
    if actual != "important local edit\n":
        pytest.fail(f"expected local edit to survive, got {actual!r}")
