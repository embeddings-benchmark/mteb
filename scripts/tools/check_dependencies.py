"""Check that the dependencies of the models and of the published package can be resolved.

`uv.lock` contains neither the versions in the models' `extra_requirements_groups` nor the legacy extras, so this runs:

- `uv pip compile --universal` for every combination of extras and versions that a model uses.
- `uv lock` on the published `pyproject.toml` (`build_package.py`), with the legacy extras declared as conflicting.
  That lock is ~100 MB, which is why it isn't committed.

It also fails if a model uses a legacy extra.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_package import filled_pyproject
from legacy_extras import LEGACY_EXTRAS

import mteb

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFLICTS = "conflicts = [\n    [\n"


def _legacy_usage() -> list[str]:
    """Return an error for every model that uses a legacy extra."""
    return [
        f"{meta.name} uses the old extra {group!r}, which is only kept for backward compatibility: list library extras "
        'and versions in extra_requirements_groups instead, e.g. ["einops", "transformers==4.42.4"]'
        for meta in mteb.get_model_metas()
        for group in meta.extra_requirements_groups or []
        if group in LEGACY_EXTRAS
    ]


def _lock_published(pyproject: str) -> str | None:
    """Return uv's error if the published pyproject.toml cannot be locked, else None."""
    if pyproject.count(CONFLICTS) != 1:
        raise ValueError(f"expected one {CONFLICTS!r} in pyproject.toml")
    members = "".join(f'        {{ extra = "{name}" }},\n' for name in LEGACY_EXTRAS)
    published = filled_pyproject(pyproject).replace(CONFLICTS, CONFLICTS + members)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "pyproject.toml").write_text(published, encoding="utf-8")
        shutil.copy(REPO_ROOT / "README.md", tmp)
        # start from the versions in the repository's lock, which is faster and keeps the versions the same
        shutil.copy(REPO_ROOT / "uv.lock", tmp)
        result = subprocess.run(
            ["uv", "lock", "--quiet"],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
    return result.stderr.strip() if result.returncode else None


def _model_combinations() -> dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]]:
    """Map each combination of extras and versions to the models that use it, if it has any versions."""
    combinations = defaultdict(list)
    for meta in mteb.get_model_metas():
        groups, requirements = meta._resolve_extras_groups()
        if requirements:
            key = (tuple(sorted(groups)), tuple(sorted(requirements)))
            combinations[key].append(str(meta.name))
    return combinations


def _resolve(groups: tuple[str, ...], requirements: tuple[str, ...]) -> str | None:
    """Return uv's error if mteb with these extras and versions cannot be resolved, else None."""
    command = ["uv", "pip", "compile", "pyproject.toml", "-", "--universal", "--quiet"]
    for group in groups:
        command += ["--extra", group]
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        input="\n".join(requirements),
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stderr.strip() if result.returncode else None


def main() -> None:
    """Run the checks and exit with an error if any of them fails."""
    errors = _legacy_usage()

    if error := _lock_published((REPO_ROOT / "pyproject.toml").read_text("utf-8")):
        errors.append(f"Cannot lock the published pyproject.toml:\n{error}")

    combinations = _model_combinations()
    with ThreadPoolExecutor() as executor:
        results = executor.map(lambda key: _resolve(*key), combinations)
    for ((groups, requirements), models), error in zip(
        combinations.items(), results, strict=True
    ):
        if error:
            errors.append(
                f"Cannot install mteb[{','.join(groups)}] with {list(requirements)}, used by {', '.join(models)}:\n{error}"
            )

    print("\n\n".join(errors))
    print(
        f"Locked the published pyproject.toml and resolved {len(combinations)} combinations of extras and versions "
        f"that models use: {len(errors)} errors."
    )
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
