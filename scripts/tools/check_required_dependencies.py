"""Check that the dependencies of the published package, with the versions it adds to the extras, can be resolved.

The release adds the versions from `mteb/models/required_dependencies.py` to the extras (`build_package.py`), so the
`uv.lock` in the repository doesn't contain them. This checks the published `pyproject.toml` instead:

- `uv lock` on it, with the extras that get versions declared as conflicting, as they would have to be in
  `pyproject.toml`. This is the lock that the published package would have (~100 MB, which is why it isn't committed).
- `uv pip compile --universal` for every combination of extras that a model uses, because the lock doesn't resolve
  conflicting extras together.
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

import mteb
from mteb.models.required_dependencies import MERGED_EXTRAS, REQUIRED_DEPENDENCIES

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFLICTS = "conflicts = [\n    [\n"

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


def _with_conflicts(published: str) -> str:
    """Declare every extra that gets versions as conflicting, so that uv resolves each of them separately."""
    if published.count(CONFLICTS) != 1:
        raise ValueError(f"Expected one {CONFLICTS!r} in pyproject.toml")
    members = "".join(
        f'        {{ extra = "{name}" }},\n' for name in REQUIRED_DEPENDENCIES
    )
    text = published.replace(CONFLICTS, CONFLICTS + members)
    conflicts = tomllib.loads(text)["tool"]["uv"]["conflicts"][0]
    if not set(REQUIRED_DEPENDENCIES) <= {c["extra"] for c in conflicts}:
        raise ValueError("Could not add the extras to the conflicts")
    return text


def _lock(published: str) -> str | None:
    """Return uv's error if the published pyproject.toml cannot be locked, else None."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "pyproject.toml").write_text(
            _with_conflicts(published), encoding="utf-8"
        )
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


def _model_jobs() -> dict[tuple[str, ...], list[str]]:
    """Map each combination of extras that a model uses, with at least one extra that gets versions, to its models."""
    jobs: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for meta in mteb.get_model_metas():
        groups = tuple(sorted(meta._resolve_extras_groups()))
        if any(group in REQUIRED_DEPENDENCIES for group in groups):
            jobs[groups].append(str(meta.name))
    return jobs


def _resolve(pyproject: Path, groups: tuple[str, ...]) -> str | None:
    """Return uv's error if mteb with these extras cannot be resolved for every platform and Python version, else None."""
    command = [
        "uv",
        "pip",
        "compile",
        str(pyproject),
        "--universal",
        "--quiet",
        "--no-header",
    ]
    for group in groups:
        command += ["--extra", group]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stderr.strip() if result.returncode else None


def main() -> None:
    """Run the checks and exit with an error if any of them fails."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    errors = _usage_errors(tomllib.loads(text)["project"]["optional-dependencies"])
    for error in errors:
        print(error)

    published = filled_pyproject(text)
    if (error := _lock(published)) is not None:
        errors.append(error)
        print(f"Cannot lock the published pyproject.toml:\n{error}\n")

    jobs = _model_jobs()
    with tempfile.TemporaryDirectory() as tmp:
        pyproject = Path(tmp) / "pyproject.toml"
        pyproject.write_text(published, encoding="utf-8")
        with ThreadPoolExecutor() as executor:
            results = list(
                executor.map(lambda groups: _resolve(pyproject, groups), jobs)
            )
    for (groups, models), error in zip(jobs.items(), results, strict=True):
        if error is not None:
            errors.append(error)
            print(
                f"Cannot install mteb[{','.join(groups)}], used by {', '.join(models)}:\n{error}\n"
            )

    print(
        f"Locked the published pyproject.toml and resolved the {len(jobs)} combinations of extras that models use: "
        f"{len(errors)} errors."
    )
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
