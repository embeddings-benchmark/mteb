"""Check that the published extras, with the versions from `mteb/models/required_dependencies.py`, can be installed.

`uv lock` checks the extras in `pyproject.toml`, but not the versions that the build adds to them (`build_package.py`).
They conflict with each other, so they cannot be in one lock. Instead this resolves, with `uv pip compile` on the
published `pyproject.toml`, every extra that the build changes and every combination of extras that a model uses, the
same way that `pip install mteb[...]` would, for every Python version that mteb supports.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_package import filled_pyproject
from packaging.specifiers import SpecifierSet

import mteb
from mteb.models.required_dependencies import MERGED_EXTRAS, REQUIRED_DEPENDENCIES

REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib


def _usage_errors(extras: dict[str, list[str]]) -> list[str]:
    """Check that every entry of REQUIRED_DEPENDENCIES is an extra, and that models don't use extras merged into another."""
    errors = [
        f"{name} is in REQUIRED_DEPENDENCIES: add `{name} = []` to the extras in pyproject.toml"
        for name in REQUIRED_DEPENDENCIES
        if name not in extras
    ]
    for meta in mteb.get_model_metas():
        for group in meta.extra_requirements_groups or []:
            # an extra that only got another's packages is empty in the repo; one with versions is still needed for them
            if group in MERGED_EXTRAS and group not in REQUIRED_DEPENDENCIES:
                errors.append(
                    f"{meta.name}: use the extra {MERGED_EXTRAS[group]!r} instead of {group!r}"
                )
    return errors


def _jobs(
    extras: dict[str, list[str]], published: dict[str, list[str]]
) -> dict[tuple[str, ...], list[str]]:
    """Map each combination of extras to check to what uses it: the models, or the published extra itself."""
    jobs: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for name, requirements in published.items():
        if requirements != extras.get(name):
            jobs[(name,)].append(f"mteb[{name}]")
    for meta in mteb.get_model_metas():
        groups = tuple(sorted(meta._resolve_extras_groups()))
        if any(group in REQUIRED_DEPENDENCIES for group in groups):
            jobs[groups].append(str(meta.name))
    return jobs


def _python_versions(requires_python: str) -> list[str]:
    """The Python versions that mteb supports, e.g. ["3.11", ..., "3.15"] for ">=3.11,<3.16"."""
    specifier = SpecifierSet(requires_python)
    return [f"3.{minor}" for minor in range(30) if f"3.{minor}" in specifier]


def _resolve(
    pyproject: Path, groups: tuple[str, ...], python_version: str
) -> str | None:
    """Return uv's error if mteb with these extras cannot be resolved, else None."""
    command = [
        "uv",
        "pip",
        "compile",
        str(pyproject),
        "--python-version",
        python_version,
        "--quiet",
        "--no-header",
    ]
    for group in groups:
        command += ["--extra", group]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stderr.strip() if result.returncode else None


def main() -> None:
    """Run the checks and exit with an error if any of them fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python-version",
        action="append",
        help="A Python version to resolve for (default: every version that mteb supports).",
    )
    args = parser.parse_args()

    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(text)["project"]
    extras = project["optional-dependencies"]
    errors = _usage_errors(extras)
    for error in errors:
        print(error)

    published = filled_pyproject(text)
    jobs = _jobs(extras, tomllib.loads(published)["project"]["optional-dependencies"])
    python_versions = args.python_version or _python_versions(
        project["requires-python"]
    )
    runs = [(groups, version) for groups in jobs for version in python_versions]
    with tempfile.TemporaryDirectory() as tmp:
        pyproject = Path(tmp) / "pyproject.toml"
        pyproject.write_text(published, encoding="utf-8")
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(lambda run: _resolve(pyproject, *run), runs))

    failures = 0
    for (groups, version), error in zip(runs, results, strict=True):
        if error is None:
            continue
        failures += 1
        print(
            f"Cannot install mteb[{','.join(groups)}] on Python {version}, used by {', '.join(jobs[groups])}:\n{error}\n"
        )
    print(
        f"Resolved {len(runs) - failures} of {len(runs)}: {len(jobs)} published extras and combinations of extras "
        f"that models use, for Python {', '.join(python_versions)}."
    )
    if errors or failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
