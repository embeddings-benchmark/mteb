"""Build `mteb` into `dist/`, with the extras filled in from `mteb/models/required_dependencies.py`.

The versions of mteb's own dependencies that models need are kept out of `pyproject.toml`, so that `uv.lock` doesn't
have to resolve them against each other. This adds them back to the published extras, so that `pip install mteb[...]`
installs the same packages as when they were in `pyproject.toml`. The build runs on a copy, so `pyproject.toml` in the
repository (and in the release commit) never changes.

Usage:
    python scripts/tools/build_package.py [--outdir dist]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION = "[project.optional-dependencies]\n"


def _required_dependencies_module() -> ModuleType:
    # loaded from its file, as importing `mteb` would need mteb's dependencies installed
    path = REPO_ROOT / "mteb" / "models" / "required_dependencies.py"
    spec = importlib.util.spec_from_file_location("required_dependencies", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def filled_extras(extras: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return the extras of `pyproject.toml` as they are published."""
    module = _required_dependencies_module()
    filled = dict(extras)
    for name, target in module.MERGED_EXTRAS.items():
        if extras.get(name) != []:
            raise ValueError(f"merged extra {name!r} must be empty in pyproject.toml")
        if not extras.get(target):
            raise ValueError(
                f"extra {name!r} is merged into {target!r}, which is missing or empty"
            )
        filled[name] = list(extras[target])
    for name, requirements in module.REQUIRED_DEPENDENCIES.items():
        if name not in extras:
            raise ValueError(f"add the extra {name!r} to pyproject.toml, even if empty")
        filled[name] = [*filled[name], *requirements]
    return filled


def filled_pyproject(pyproject: str) -> str:
    """Return `pyproject.toml` with the published extras."""
    extras = tomllib.loads(pyproject)["project"]["optional-dependencies"]
    filled = filled_extras(extras)

    start = pyproject.index(SECTION) + len(SECTION)
    end = pyproject.find("\n[", start)
    section = pyproject[start:end]
    for name, requirements in filled.items():
        if requirements == extras.get(name):
            continue
        line = f"{name} = {json.dumps(requirements)}"
        section, count = re.subn(
            rf"^{re.escape(name)} = \[[^\]\n]*\].*$", line, section, flags=re.M
        )
        if count != 1:
            raise ValueError(
                f"expected the extra {name!r} on one line in pyproject.toml"
            )
    pyproject = pyproject[:start] + section + pyproject[end:]

    if tomllib.loads(pyproject)["project"]["optional-dependencies"] != filled:
        raise ValueError("the filled pyproject.toml does not have the expected extras")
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
