# AGENTS.md

Instructions for coding agents working on MTEB. They add to the human documentation, which you should read first for
the area you touch:

- [Setup, linting, PRs](docs/CONTRIBUTING.md)
- [Adding a task](docs/contributing/adding_a_dataset.md)
- [Adding a model](docs/contributing/adding_a_model.md)
- [Adding a benchmark](docs/contributing/adding_a_benchmark.md)

## Working rules

- "Review", "check" or "update the PR" means reading and local changes. Don't commit, push, edit a PR description or
  post a comment unless asked to.
- Don't open an issue and then immediately a PR for it, for features or fixes. If you already have the change, open
  only the PR and describe the problem there. An issue is for something to discuss or leave for later.
- Don't write to or tag maintainers because CI is failing: they probably already know and can read the logs
  themselves. Read the logs and fix what your change broke.
- When asked to write a PR description or review comment, keep it short and limited to what was asked. PR descriptions
  over 2,000 characters are flagged.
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

The model loading CI is not proof that a model works: it loads only the first `ModelMeta` of each changed file and
skips models with 2B or more parameters or without `n_parameters`. Check yourself that every `revision` exists.

## Tasks

### Metadata

- Fill every field from a source you can point to. Don't invent `date`, `annotations_creators`, `sample_creation` or
  `dialect` to satisfy the tests. If you can't find a value, say so.
- `license` is a lowercase identifier such as `cc-by-4.0`, or a URL for a custom license. Use `"not specified"` if
  the source states none, and don't assume one from the code repository or a similar dataset.
- Tell the user if the license forbids redistribution, or if the sources of the data disagree about it. A
  re-uploaded dataset should state its license on the dataset card.
- `bibtex_citation` is copied from the publisher (for example ACL Anthology or arXiv), not written from memory.
  Compare with the citation of other tasks built on the same data.

### Data and implementation

- Verify against the source, not the task description: read the paper, and when the authors released code, check what
  it really does. Paper text and code often differ. The released code is what produced their numbers.
- Check that counts in the description match the descriptive statistics and the data creation script.
- Check the license at the origin of the data (project page, repository, source media), not only on the HF card.
  Audio or video taken from YouTube and similar sites often can't carry the license the uploader claims.
- Descriptive statistics don't detect every flaw. Look for answers that leak through the text, file names, recording
  conditions or speaker identity, train/test overlap, tasks solvable without one of their modalities, and scores
  that are random or near perfect.
- A loader that drops rows must fail loudly on unexpected errors. A broad `except` that skips rows silently shrinks
  the dataset.
- Images are expected to be RGB in the dataset itself. Don't add `.convert("RGB")` to model wrappers.
- Never change the data or scoring of a published task, or the task list of a published benchmark, in place. Create a
  new version (see "Improving or cleaning a task").

## Models

### Metadata

Start from the generated metadata instead of writing it by hand. This reads the Hub without downloading the weights:

```python
from mteb.models import ModelMeta

print(ModelMeta.from_hub("org/model").to_python())
```

The output is a draft. Check or fill these before using it:

- `embed_dim` is the backbone's `hidden_size`, which is wrong if the model has a projection layer or supports several
  dimensions.
- `max_tokens` comes from `max_position_embeddings` where present. The tokenizer or Sentence Transformers config can
  set a lower limit.
- `n_embedding_parameters` is estimated as `vocab_size * hidden_size`. `n_parameters` is `None` without safetensors
  weights.
- `similarity_fn_name` defaults to cosine when the repository doesn't state it.
- `revision` is the latest commit at the time you ran it.
- `loader`, `model_type` and `modalities` are detected automatically.
- `license`, `languages`, `adapted_from` and `release_date` come from the Hub, which can be incomplete or wrong.
  A license of `other` becomes `None`.
- `open_weights`, `use_instructions`, `training_datasets`, `public_training_code`, `public_training_data` and
  `citation` are not filled in.

Leave a value `None` if no source states it.

### Implementation

- Take pooling, normalization, prompts, similarity function, max length, video frame count and dtype from the model
  card, configs and the authors' inference code. Don't guess and don't copy them from a sibling `ModelMeta`.
- Don't change implementation details of an existing model without saying that it can change scores and needs a rerun.
- `training_datasets`: `get_training_datasets()` returns `None` as soon as the field is `None`, even if
  `adapted_from` is set. Use `set()` when a finetune's own data is unknown or empty but the base model's data should
  be inherited. Use `None` when nothing is known.
- Arguments passed through `mteb.get_model(...)` are saved as experiment settings in results. Never make credentials,
  tokens or endpoints that contain secrets loader arguments. Optional behaviour that isn't the authors' default
  (other pooling, listwise reranking) fits as a loader argument, so it is recorded as an experiment.
- MTEB selects how to run a model from the methods it has. A reranker defines `predict` and must not also define
  `encode`.

## Reviewing PRs

For task and model PRs, compare the implementation with the paper and the authors' code, using the checks in "Tasks"
and "Models" above.

- Read the existing discussion first, and check which requests the latest commits really resolve.
- Reported scores that match old results to the last digit after an implementation change are suspicious: runs on
  other hardware normally differ slightly.
- Check that a problem exists in the code or data before reporting it, and separate it from problems that were there
  before the PR.
