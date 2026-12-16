# AGENTS.md

Instructions for coding agents working on MTEB. They add to the human documentation, which you should read first for
the area you touch:

- [Setup, linting, PRs](docs/CONTRIBUTING.md)
- [Adding a task](docs/contributing/adding_a_dataset.md)
- [Adding a model](docs/contributing/adding_a_model.md)
- [Adding a benchmark](docs/contributing/adding_a_benchmark.md)

The rendered documentation is also available as plain text at https://docs.mteb.org/llms.txt.

## Working rules

- "Review", "check" or "update the PR" means reading and local changes. Don't commit, push, edit a PR description or
  post a comment unless asked to.
- Don't open an issue and then immediately a PR for it, for features or fixes. If you already have the change, open
  only the PR and describe the problem there. An issue is for something to discuss or leave for later.
- Don't write to or tag maintainers, for example because CI is failing: they can read the logs themselves. Read the
  logs and fix what your change broke.
- When asked to write a PR description or review comment, keep it short and limited to what was asked. PR descriptions
  over 2,000 characters are flagged.
- Prefix PR titles with `model:`, `dataset:` or `fix:` where they apply. These trigger a release, see
  [Semantic Versioning](docs/CONTRIBUTING.md#semantic-versioning-and-releases).
- Make the smallest change that solves the problem. Don't add abstractions, defensive checks for niche cases or
  support for every possible model. Reuse existing wrappers, collators and helpers before writing new ones.
- Don't add comments that restate the code, in particular inside `ModelMeta(...)`. Do explain behaviour that looks
  wrong but is intentional, with a link to the upstream code it mirrors.
- Report what you verified and what you only inferred from reading code. Never state that scores are reproduced
  unless you ran them.

## Running things

- `make test` runs `pytest -n auto`, and some tests load models or download data. While iterating, run only the test
  files for your change.
- Ask before downloading large model weights or datasets. To inspect data, stream a few rows
  (`load_dataset(..., streaming=True)`) or read the dataset card.
- Before a PR: `make lint` and `make typecheck`.
- `make dataset-load-test-pr` and `make model-load-test` compare **committed** changes against `origin/<base>`, so
  they ignore your uncommitted work.

## Tests

**Don't add tests for an individual task or model implementation.** Existing tests are parametrized over the
registries and pick up new entries automatically. Put throwaway checks outside the repository.

Add a test only when you change shared behaviour (abstasks, evaluators, shared wrappers, collators, cache, results,
API). Extend an existing test file, keep the test small, and prefer the helpers in `mteb/mocks` and
`tests/mock_models.py` to patching a real model.

What to run for a new task:

```bash
pytest tests/test_tasks/test_metadata.py -k MyTaskName
pytest tests/test_tasks/test_task_quality.py tests/test_validate_metadata
```

What to run for a new model:

```bash
pytest tests/test_models/test_model_meta.py tests/test_validate_metadata
pytest tests/test_import_hygiene.py tests/test_ensure_no_torch_at_import.py
mteb mock-run -m org/model  # loads the real model, see "Running things"
```

Don't make CI pass by adding a new task or model to an exception list (`KNOWN_ISSUES`, `_HISTORIC_DATASETS`,
`_MISSING_N_EMBEDDING_MODELS`, citation allowlists). Fix the data or metadata. If a check is a false positive, say so
and let the user decide.

## Tasks

### Metadata

- Fill every field from a source you can point to. Don't invent `date`, `annotations_creators`, `sample_creation` or
  `dialect` to satisfy the tests. If you can't find a value, say so.
- The format of each field is defined in the docstring of [`TaskMetadata`](mteb/abstasks/task_metadata.py).
- Check the license as described in [Common review issues](docs/contributing/adding_a_dataset.md#common-review-issues).
  Don't assume it from the code repository or a similar dataset. Tell the user if the license forbids redistribution,
  or if the sources of the data disagree about it. A re-uploaded dataset should state its license on the dataset card.
- `bibtex_citation` is copied from the publisher (for example ACL Anthology or arXiv), not written from memory.
  Compare with the citation of other tasks built on the same data and double check it against the source.

### Data and implementation

- Verify against the source, not the task description: read the paper, and when the authors released code, check what
  it really does. Paper text and code often differ. The released code is what produced their numbers. Tell the user
  where they differ, so it can be stated in the PR.
- Check that counts in the description match the descriptive statistics and the data creation script.
- Beyond the [Common review issues](docs/contributing/adding_a_dataset.md#common-review-issues) in the dataset guide,
  look for tasks solvable without one of their modalities, and for random or near perfect scores.
- A loader that drops rows must fail loudly on unexpected errors. A broad `except` that skips rows silently shrinks
  the dataset.
- Images are expected to be RGB in the dataset itself. Don't add `.convert("RGB")` to model wrappers.

## Models

### Metadata

Start from the generated metadata instead of writing it by hand. This reads the Hub without downloading the weights:

```python
from mteb.models import ModelMeta

print(ModelMeta.from_hub("org/model").to_python())
```

The output is a draft: check it as described in the docstrings of `ModelMeta.from_hub` and
[`ModelMeta`](mteb/models/model_meta.py), which defines every field. Leave a value `None` if no source states it.

### Implementation

- Take pooling, normalization, prompts, similarity function, max length, video frame count and dtype from the model
  card, configs and the authors' inference code. Don't guess and don't copy them from a sibling `ModelMeta`.
- Don't change implementation details of an existing model without saying that it can change scores and needs a rerun.
- Optional behaviour that isn't the authors' default (other pooling, listwise reranking) fits as a loader argument,
  so it is recorded as an experiment.
- MTEB selects how to run a model from the methods it has. A reranker defines `predict` and must not also define
  `encode`.
- List what a model needs in `extra_requirements_groups`: library extras (`einops`) and versions
  (`transformers==4.51.0`, or `pylate>=1.3.1`, which limits the version of sentence-transformers). Don't add an extra
  for a single model or for a package that conflicts with the other extras, and don't use or extend the legacy extras
  in `scripts/tools/legacy_extras.py` (empty in `pyproject.toml`): they only exist for backward compatibility.

## Submitting results

Results go to the [results repository](https://github.com/embeddings-benchmark/results), see
[Submit results](docs/contributing/submitting_results.md).

- The PR description must contain the checklist from its
  [PR template](https://github.com/embeddings-benchmark/results/blob/main/.github/pull_request_template.md).
  [`mteb submit-results`](docs/contributing/submitting_results.md#submitting-results) adds it. Never tick the last
  point, that the model was not trained on the evaluation data: a human has to fill it in.
- Keep the description short: the models, the tasks and anything unusual about the run.
- Run the tests of the results repository before opening the PR: `make install-for-tests` and `make test`.

## Reviewing PRs

For task and model PRs, compare the implementation with the paper and the authors' code, using the checks in "Tasks"
and "Models" above.

- Read the existing discussion first, and check which requests the latest commits really resolve.
- Reported scores that match old results to the last digit after an implementation change are suspicious: runs on
  other hardware normally differ slightly.
- Check that a problem exists in the code or data before reporting it, and separate it from problems that were there
  before the PR.
