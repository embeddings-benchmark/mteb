---
title: "Setting Up MTEB"
icon: lucide/user-pen
---

# Setting Up MTEB
 We welcome contributions. Please see the current open issues or open an issue yourself. Once you have decided on what you'd like to contribute, this document describes how to set up the repository for development.


### Development Installation

MTEB uses [uv](https://docs.astral.sh/uv/) for dependency management:

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/embeddings-benchmark/mteb
cd mteb
make install  # or: uv sync --extra image --group dev
```

You can see what each `make` command does in the [Makefile](https://github.com/embeddings-benchmark/mteb/blob/main/Makefile).

### Running Tests
To run the tests, you can use the following command:

```bash
make test
```

This is also run by the CI pipeline, so you can be sure that your changes do not break the package. We recommend running the tests in the lowest version of Python supported by the package (see the pyproject.toml) to ensure compatibility.

### Running linting
To run the linting before a PR, you can use the following command:

```bash
make lint
```

This command is equivalent to the command run during CI. It will check for code style and formatting issues.


### Running type checks
To run the type checks before a PR, you can use the following command:

```bash
make typecheck
```

This command is equivalent to the one run during CI. It will use mypy and [ty](https://docs.astral.sh/ty/) to check for issues with type declarations.


## Pull Requests

If you already have a fix or feature ready, open only the pull request and describe the problem in it. Don't create an issue and then immediately a pull request for it, as this only adds noise. Open an issue when you want to discuss a change before working on it, or report something you won't fix yourself.

When opening a pull request, please keep the description concise and focused on what reviewers need to know: what changed, why, and any relevant context (e.g. linked issues, benchmark numbers, breaking changes). Long descriptions are usually a sign that the PR should be split up or the summary trimmed down.

To avoid straining our reviewers, PR descriptions are limited to 2,000 characters. PRs exceeding this limit will be automatically marked, and authors will be prompted to reduce the length. In a few cases, there might be justification for long posts, such as results tables. Reviewers might close long PRs without providing a reason.

Keep each pull request to one change. For example, add tasks, benchmarks and fixes to shared code separately. If you use a coding agent, point it to [`AGENTS.md`](https://github.com/embeddings-benchmark/mteb/blob/main/AGENTS.md), and check its output yourself before requesting a review.

Don't tag maintainers unless you have an explicit reason to. Maintainers can see when tests are failing, so you don't need to tag us for that: check the logs and fix the failures caused by your change. If you have been waiting for a review for more than a week, we might have overlooked your PR, and it is fine to tag a maintainer. Be aware that we might also simply not have had the time yet.

## Semantic Versioning and Releases
MTEB follows [semantic versioning](https://semver.org/). This means that the version number of the package is composed of three numbers: `MAJOR.MINOR.PATCH`. This allows us to use existing tools to manage the versioning of the package automatically. For maintainers (and contributors), this means that commits with the following prefixes will automatically trigger a version bump:

- `fix:` for patches
- `model:` for new models
- `dataset:` for new datasets and benchmarks
- `feat:` for minor versions
- `breaking:` for major versions

Any commit with one of these prefixes will trigger a version bump upon merging to the main branch, as long as the tests pass. A version bump will then trigger a new release on PyPI as well as a new release on GitHub.

Other prefixes will not trigger a version bump. For example, `docs:`, `chore:`, `refactor:`, etc., however they will structure the commit history and the changelog. You can find more information about this in the [python-semantic-release documentation](https://python-semantic-release.readthedocs.io/en/latest/). If you do not intend to trigger a version bump, you're not required to follow this convention when contributing to MTEB.
