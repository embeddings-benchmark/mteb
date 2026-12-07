"""Check that the models' `required_dependencies` and the published extras can be installed.

`uv lock` checks the extras in `pyproject.toml`, but not `mteb/models/required_dependencies.py`, which the build adds
to the published extras (`scripts/build_package.py`). This resolves, with `uv pip compile` on the published
`pyproject.toml`, every extra that the build changes and every combination of extras and `required_dependencies` that a
model uses, the same way that `pip install mteb[...] "transformers==..."` would.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mteb
from mteb.models.required_dependencies import MERGED_EXTRAS, REQUIRED_DEPENDENCIES

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_package import filled_pyproject  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib


def _usage_errors() -> list[str]:
    """Check that the models take their versions from REQUIRED_DEPENDENCIES and agree with the extras they use."""
    known = {r for requirements in REQUIRED_DEPENDENCIES.values() for r in requirements}
    errors = []
    for meta in mteb.get_model_metas():
        requirements = list(meta.required_dependencies or [])
        unknown = [r for r in requirements if r not in known]
        if unknown:
            errors.append(
                f"{meta.name}: add {unknown} to REQUIRED_DEPENDENCIES and use it from there"
            )
        for group in meta.extra_requirements_groups or []:
            if group in MERGED_EXTRAS:
                errors.append(
                    f"{meta.name}: use the extra {MERGED_EXTRAS[group]!r} instead of {group!r}"
                )
            missing = [
                r for r in REQUIRED_DEPENDENCIES.get(group, []) if r not in requirements
            ]
            if missing:
                errors.append(
                    f"{meta.name}: the published extra {group!r} also requires {missing}"
                )
    return errors


def _jobs(
    extras: dict[str, list[str]], published: dict[str, list[str]]
) -> dict[tuple, list[str]]:
    """Map each (extras, requirements) to check to what uses it: the models, or the published extra itself."""
    jobs: dict[tuple, list[str]] = defaultdict(list)
    for name, requirements in published.items():
        if requirements != extras.get(name):
            jobs[((name,), ())].append(f"mteb[{name}]")
    for meta in mteb.get_model_metas():
        if meta.required_dependencies:
            groups = tuple(sorted(meta._resolve_extras_groups()))
            jobs[(groups, tuple(meta.required_dependencies))].append(str(meta.name))
    return jobs


def _resolve(
    pyproject: Path,
    groups: tuple[str, ...],
    requirements: tuple[str, ...],
    python_version: str,
) -> str | None:
    """Return uv's error if mteb with these extras and requirements cannot be resolved, else None."""
    with tempfile.TemporaryDirectory() as tmp:
        requirements_file = Path(tmp) / "requirements.in"
        requirements_file.write_text("\n".join(requirements) + "\n")
        command = [
            "uv",
            "pip",
            "compile",
            str(pyproject),
            str(requirements_file),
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
        default=f"{sys.version_info.major}.{sys.version_info.minor}",
        help="The Python version to resolve for (default: the running one).",
    )
    args = parser.parse_args()

    errors = _usage_errors()
    for error in errors:
        print(error)

    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    published = filled_pyproject(text)
    jobs = _jobs(
        tomllib.loads(text)["project"]["optional-dependencies"],
        tomllib.loads(published)["project"]["optional-dependencies"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        pyproject = Path(tmp) / "pyproject.toml"
        pyproject.write_text(published, encoding="utf-8")
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(
                executor.map(
                    lambda job: _resolve(
                        pyproject, job[0], job[1], args.python_version
                    ),
                    jobs,
                )
            )

    failures = 0
    for ((groups, requirements), users), error in zip(
        jobs.items(), results, strict=True
    ):
        if error is None:
            continue
        failures += 1
        print(
            f"Cannot install mteb[{','.join(groups)}] with {list(requirements)}, used by {', '.join(users)}:\n{error}\n"
        )
    print(
        f"Resolved {len(jobs) - failures} of {len(jobs)} published extras and combinations of extras and "
        f"required_dependencies for Python {args.python_version}."
    )
    if errors or failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
