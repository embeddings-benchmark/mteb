"""Check that each model's `required_dependencies` can be installed together with mteb and the model's extras.

`uv lock` checks the extras, but `required_dependencies` are not part of the lock. This resolves every combination of
extras and `required_dependencies` that a model uses with `uv pip compile`, the same way that
`pip install mteb[...] "transformers==..."` would.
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

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _combinations() -> dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]]:
    """Map each (extras, required_dependencies) combination to the models that use it."""
    combinations: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = (
        defaultdict(list)
    )
    for meta in mteb.get_model_metas():
        if not meta.required_dependencies:
            continue
        groups = tuple(sorted(meta._resolve_extras_groups()))
        combinations[(groups, tuple(meta.required_dependencies))].append(str(meta.name))
    return combinations


def _resolve(
    groups: tuple[str, ...], requirements: tuple[str, ...], python_version: str
) -> str | None:
    """Return uv's error if mteb with these extras and requirements cannot be resolved, else None."""
    with tempfile.TemporaryDirectory() as tmp:
        requirements_file = Path(tmp) / "requirements.in"
        requirements_file.write_text("\n".join(requirements) + "\n")
        command = [
            "uv",
            "pip",
            "compile",
            str(PYPROJECT),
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
    """Resolve every combination and exit with an error if any of them fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python-version",
        default=f"{sys.version_info.major}.{sys.version_info.minor}",
        help="The Python version to resolve for (default: the running one).",
    )
    args = parser.parse_args()

    combinations = _combinations()
    with ThreadPoolExecutor(max_workers=8) as executor:
        errors = list(
            executor.map(
                lambda combination: _resolve(
                    combination[0], combination[1], args.python_version
                ),
                combinations,
            )
        )

    failures = 0
    for ((groups, requirements), models), error in zip(
        combinations.items(), errors, strict=True
    ):
        if error is None:
            continue
        failures += 1
        print(
            f"Cannot install mteb[{','.join(groups)}] with {list(requirements)}, "
            f"used by {', '.join(models)}:\n{error}\n"
        )
    print(
        f"Resolved {len(combinations) - failures} of {len(combinations)} combinations of extras and "
        f"required_dependencies for Python {args.python_version}."
    )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
