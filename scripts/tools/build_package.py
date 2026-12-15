"""Build `mteb` into `dist/`, with the old model-specific extras filled in from `legacy_extras.py`.

They are empty in `pyproject.toml` to keep `uv.lock` small. The build runs on a copy, so `pyproject.toml` in the
repository (and in the release commit) never changes.

Usage:
    python scripts/tools/build_package.py [--outdir dist]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from legacy_extras import LEGACY_EXTRAS

REPO_ROOT = Path(__file__).resolve().parents[2]


def filled_pyproject(pyproject: str) -> str:
    """Return `pyproject.toml` as it is published, with the legacy extras filled in."""
    for name, requirements in LEGACY_EXTRAS.items():
        empty = f"\n{name} = []\n"
        if pyproject.count(empty) != 1:
            raise ValueError(f"expected one line `{name} = []` in pyproject.toml")
        pyproject = pyproject.replace(empty, f"\n{name} = {json.dumps(requirements)}\n")
    return pyproject


def build_copy(pyproject: str, outdir: Path) -> None:
    """Build the sdist and wheel of a copy of the repository with the given `pyproject.toml` into `outdir`."""
    # the build only sees what is copied below, so a packaging file added later would be ignored silently
    unsupported = [
        f for f in ("MANIFEST.in", "setup.py", "setup.cfg") if (REPO_ROOT / f).exists()
    ]
    if unsupported:
        raise ValueError(
            f"{unsupported} are not copied into the build; update this script"
        )

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        (src / "pyproject.toml").write_text(pyproject, encoding="utf-8")
        for name in ("README.md", "LICENSE"):
            shutil.copy(REPO_ROOT / name, src / name)
        shutil.copytree(
            REPO_ROOT / "mteb",
            src / "mteb",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--outdir",
                str(outdir.resolve()),
                str(src),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=REPO_ROOT / "dist")
    args = parser.parse_args()
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    build_copy(filled_pyproject(pyproject), args.outdir)


if __name__ == "__main__":
    main()
