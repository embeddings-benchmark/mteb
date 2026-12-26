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

### Writing tests

Avoid mocks and monkeypatching when you can test the behavior directly with small inputs. For example, test prompt selection with a few dictionaries instead of patching a model loader. If you need a stand-in for a model or task, reuse the helpers in `mteb/mocks` or `tests/mock_models.py` where possible.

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
Minor and major releases go out as soon as the Test workflow passes on the latest commit on `main`. They include any pending patches. If only patches are pending, the release workflow publishes them together at 00:00 UTC each day, provided Test has passed on the current commit. If no commits call for a version bump, the workflow skips the release.

MTEB follows [semantic versioning](https://semver.org/). Use these prefixes in PR titles so the squash commit carries the intended bump. The largest bump in the batch wins.

- **Patch** for `fix:`, `patch:`, `perf:`, `model:` and `dataset:`
- **Minor** for `feat:`, `minor:` and `benchmark:`
- **Major** for `breaking:`, a `!` before the colon (for example `feat!:`), or a `BREAKING CHANGE:` footer

Scopes such as `fix(cli):` are supported. Other prefixes such as `docs:`, `chore:` and `refactor:` are included in the next release without triggering one themselves.

`prepare-release.yml` pushes the version commit and tag together using the `RELEASE` token. A version tag such as `2.28.6` triggers `release.yml`, which builds and smoke tests the wheel and source distribution for both `mteb` and `mteb-core`. It publishes them with attestations to PyPI and attaches the distributions to a GitHub release.

Both PyPI projects use Trusted Publishing from `release.yml`. The publishing job runs in the `pypi` GitHub environment. If publishing fails, rerun the failed job in GitHub Actions to reuse the built distributions.
