"""Collect values from the mteb registries of both the base branch and the current checkout."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_in(repo_dir: Path, code: str) -> Any:  # noqa: ANN401
    """Run `code` against the mteb package in `repo_dir` and parse the JSON it prints last."""
    # a subprocess started in `repo_dir` imports that checkout instead of the installed one
    output = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_dir,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    return json.loads(output.splitlines()[-1])


def _git(*args: str) -> None:
    # stdout is redirected to stderr as callers may have their own stdout evaluated by a shell
    subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, stdout=sys.stderr)


def snapshot_base_and_head(base_branch: str, code: str) -> tuple[Any, Any]:
    """Results of `code` on `origin/<base_branch>` and on the current checkout."""
    _git("fetch", "origin", base_branch)
    with tempfile.TemporaryDirectory() as tmp_dir:
        worktree = Path(tmp_dir) / "base"
        _git("worktree", "add", "--detach", str(worktree), f"origin/{base_branch}")
        try:
            base = _run_in(worktree, code)
        finally:
            _git("worktree", "remove", "--force", str(worktree))
    return base, _run_in(REPO_ROOT, code)
