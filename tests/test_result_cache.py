"""Test cases for the ResultCache class in the mteb.cache module."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest

import mteb
from mteb._reversible_workflow.git_utils import _git
from mteb.cache import LoadExperimentEnum, ResultCache
from mteb.cache.result_cache import (
    CopyResultsAction,
    _model_results_dir,
    _prepare_pr_body,
)
from mteb.mocks.mock_tasks import MockMultilingualRetrievalTask, MockRetrievalTask
from mteb.mocks.mock_tasks.clustering import MockMultilingualClusteringTask
from mteb.models import ModelMeta
from mteb.results import TaskResult
from tests.conftest import _skip_if_datasets_too_old
from tests.mock_models import MockSentenceTransformer

test_cache_path = Path(__file__).parent / "mock_mteb_cache"


def test_result_cache() -> None:
    cache = ResultCache(cache_path=test_cache_path)

    assert cache.has_remote is True, "Cache should not have a remote repository"

    # load known results from the cache
    result = cache.load_task_result(
        "BornholmBitextMining",
        "sentence-transformers/all-MiniLM-L6-v2",
        model_revision="8b3219a92973c328a8e22fadcfa821b5dc75636a",
        raise_if_not_found=True,
    )
    result = cache.load_task_result(
        "BornholmBitextMining",
        "sentence-transformers/all-MiniLM-L6-v2",
        raise_if_not_found=True,
    )

    assert isinstance(result, TaskResult), "Loaded result should be a TaskResult"
    assert result.task_name == "BornholmBitextMining", "Task name should match"


@pytest.mark.parametrize("from_env", [False, True])
def test_result_cache_expands_home(
    from_env: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("MTEB_CACHE", "~/results")
    monkeypatch.chdir(tmp_path)

    cache = ResultCache() if from_env else ResultCache("~/results")

    assert cache.cache_path == home / "results"
    assert not (tmp_path / "~").exists()


def test_get_cache_path() -> None:
    cache = ResultCache(cache_path=test_cache_path)
    paths = cache.get_cache_paths(require_model_meta=False, include_remote=False)

    assert isinstance(paths, list), "Cache paths should be a list"
    assert isinstance(paths[0], Path), "Cache paths should be a list of Paths"

    paths_w_meta = cache.get_cache_paths(require_model_meta=True, include_remote=False)
    assert len(paths_w_meta) < len(paths), (
        "Paths with model meta should be fewer than without"
    )

    paths_w_remote = cache.get_cache_paths(
        include_remote=True, require_model_meta=False
    )

    assert len(paths_w_remote) > len(paths), (
        "Paths with remote should be at least as many as without"
    )

    known_model = "sentence-transformers/average_word_embeddings_levy_dependency"

    paths_for_model = cache.get_cache_paths(
        models=[known_model], require_model_meta=False
    )
    assert len(paths_for_model) > 0, "Should return paths for the specified model"


def test_get_models_and_tasks() -> None:
    cache = ResultCache(cache_path=test_cache_path)

    models = cache.get_models()
    assert isinstance(models, list), "Models should be a list"
    assert isinstance(models[0], tuple) and len(models[0]) == 2, (
        "Models should be a list of tuples (model_name, model_revision)"
    )

    tasks = cache.get_task_names()
    assert isinstance(tasks, list), "Tasks should be a list"
    assert isinstance(tasks[0], str), "Tasks should be a list of task names"

    known_model = "sentence-transformers__average_word_embeddings_levy_dependency"
    known_revision = "6d9c09a789ad5dd126b476323fccfeeafcd90509"

    assert known_model in [mdl[0] for mdl in models], (
        "Known model should be in the results"
    )
    assert known_revision in [mdl[1] for mdl in models if mdl[0] == known_model], (
        "Known revision should be in the results for the known model"
    )


def test_no_duplicates_in_models() -> None:
    """Test that get_models() returns no duplicates (issue #3173)."""
    cache = ResultCache(cache_path=test_cache_path)

    models = cache.get_models()

    # Check that there are no duplicates
    assert len(models) == len(set(models)), (
        f"get_models() returned {len(models)} models but {len(set(models))} unique models. "
        "There should be no duplicates."
    )


def test_no_duplicates_in_tasks() -> None:
    """Test that get_task_names() returns no duplicates (issue #3173)."""
    cache = ResultCache(cache_path=test_cache_path)

    tasks = cache.get_task_names()

    # Check that there are no duplicates
    assert len(tasks) == len(set(tasks)), (
        f"get_task_names() returned {len(tasks)} tasks but {len(set(tasks))} unique tasks. "
        "There should be no duplicates."
    )


def test_cached_results_round_trip(tmp_path: Path) -> None:
    results = ResultCache(test_cache_path).load_results()
    path = tmp_path / "results.json"
    results.to_disk(path)
    restored = mteb.BenchmarkResults.from_disk(path)
    assert restored.model_revisions == results.model_revisions
    assert restored.task_names == results.task_names


def test_load_results():
    cache = ResultCache(cache_path=test_cache_path)

    results = cache.load_results()

    known_model = "sentence-transformers/average_word_embeddings_levy_dependency"
    known_revision = "6d9c09a789ad5dd126b476323fccfeeafcd90509"

    assert known_model in [res.model_name for res in results]
    assert known_revision in [
        res.model_revision for res in results if res.model_name == known_model
    ], "Known revision should be in the results"


@pytest.mark.parametrize("benchmark_first", [True, False])
def test_load_results_rejects_mixed_benchmarks_and_tasks(benchmark_first: bool):
    cache = ResultCache(cache_path=test_cache_path)
    tasks = [mteb.get_benchmark("BEIR"), "STS12"]
    if not benchmark_first:
        tasks.reverse()

    with pytest.raises(TypeError, match="cannot mix benchmarks"):
        cache.load_results(tasks=iter(tasks))


def test_load_result_specific_model():
    cache = ResultCache(cache_path=test_cache_path)

    model = "sentence-transformers/average_word_embeddings_levy_dependency"
    results = cache.load_results(models=[model], require_model_meta=False)

    model_names = {mdl_res.model_name for mdl_res in results.model_results}
    assert len(model_names) == 1, "Should only have one model in the results"
    assert model in model_names, "Model should be in the results"


@pytest.mark.parametrize("as_iterator", [False, True], ids=["list", "iterator"])
def test_load_results_empty_models_and_tasks(as_iterator):
    cache = ResultCache(cache_path=test_cache_path)
    all_results = cache.load_results(require_model_meta=False)
    assert all_results.model_results

    # Empty models preserve the existing behavior of loading every model.
    empty_models = iter([]) if as_iterator else []
    results = cache.load_results(models=empty_models, require_model_meta=False)
    assert [r.model_dump_json(exclude={"model_meta"}) for r in results] == [
        r.model_dump_json(exclude={"model_meta"}) for r in all_results
    ]

    empty_tasks = iter([]) if as_iterator else []
    assert not cache.load_results(
        tasks=empty_tasks, require_model_meta=False
    ).model_results


@pytest.mark.parametrize("as_iterator", [False, True], ids=["list", "iterator"])
def test_load_results_with_task_objects(as_iterator):
    cache = ResultCache(cache_path=test_cache_path)
    task_names = ["Banking77Classification", "BelebeleRetrieval"]
    tasks = [mteb.get_task(name) for name in task_names]
    expected = cache.load_results(tasks=task_names, require_model_meta=False)
    results = cache.load_results(
        tasks=iter(tasks) if as_iterator else tasks,
        require_model_meta=False,
    )

    assert {
        task.task_name for result in results for task in result.task_results
    } == set(task_names)
    assert [r.model_dump_json(exclude={"model_meta"}) for r in results] == [
        r.model_dump_json(exclude={"model_meta"}) for r in expected
    ]


def test_filter_with_modelmeta():
    cache = ResultCache(cache_path=test_cache_path)

    base = test_cache_path / "results"
    model_meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")

    model_name = model_meta.model_name_as_path()
    model_revision_1 = model_meta.revision
    model_revision_1 = cast("str", model_revision_1)
    sample_paths = [
        base / model_name / model_revision_1 / "task1.json",
        base / model_name / model_revision_1 / "task2.json",
        base / model_name / "revision" / "task1.json",
        base / "not_existing_model" / "revision" / "task2.json",
    ]

    filtered = cache._filter_paths_by_model_and_revision(sample_paths, [model_meta])

    expected = {
        (
            "sentence-transformers__all-MiniLM-L6-v2",
            "8b3219a92973c328a8e22fadcfa821b5dc75636a",
        )
    }
    actual = {(p.parent.parent.name, p.parent.name) for p in filtered}
    assert actual == expected


def test_filter_with_string_models():
    cache = ResultCache(cache_path=test_cache_path)

    base = test_cache_path / "results"
    model_meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")

    model_name = model_meta.model_name_as_path()
    model_revision_1 = model_meta.revision
    model_revision_1 = cast("str", model_revision_1)
    sample_paths = [
        base / model_name / model_revision_1 / "task1.json",
        base / model_name / model_revision_1 / "task2.json",
        base / model_name / "revision" / "task1.json",
        base / "not_existing_model" / "revision" / "task2.json",
    ]

    filtered = cache._filter_paths_by_model_and_revision(sample_paths, [model_name])

    expected = {
        (
            "sentence-transformers__all-MiniLM-L6-v2",
            "8b3219a92973c328a8e22fadcfa821b5dc75636a",
        ),
        ("sentence-transformers__all-MiniLM-L6-v2", "revision"),
    }
    actual = {(p.parent.parent.name, p.parent.name) for p in filtered}
    assert actual == expected


def test_cache_filter_languages():
    cache = ResultCache(cache_path=test_cache_path)

    task = MockMultilingualClusteringTask()
    results = cache.load_results(
        tasks=[task],
        validate_and_filter=True,
    )
    assert len(results.model_results[0].task_results[0].scores["test"]) == 2
    task = task.filter_languages(["eng"])
    eng_results = cache.load_results(tasks=[task], validate_and_filter=True)
    assert len(eng_results.model_results[0].task_results[0].scores["test"]) == 1


def test_cache_filter_task_shared_between_benchmarks():
    cache = ResultCache(cache_path=test_cache_path)
    benchmarks = [
        mteb.Benchmark(
            name=lang, tasks=[MockMultilingualClusteringTask().filter_languages([lang])]
        )
        for lang in ("eng", "fra")
    ]

    results = cache.load_results(tasks=benchmarks, validate_and_filter=True)

    scores = results.model_results[0].task_results[0].scores["test"]
    assert {s["hf_subset"]: s["main_score"] for s in scores} == {"eng": 1.0, "fra": 1.0}


def test_cache_load_different_subsets():
    cache = ResultCache(cache_path=test_cache_path)

    task = mteb.get_task(
        "BelebeleRetrieval", hf_subsets=["acm_Arab-acm_Arab", "nld_Latn-nld_Latn"]
    )
    model1 = mteb.get_model_meta(
        "sentence-transformers/all-MiniLM-L6-v2"
    )  # model have only arab subset results
    model2 = mteb.get_model_meta(
        "mteb/baseline-random-encoder"
    )  # model have all subsets results

    result1 = cache.load_results(
        models=[
            model1,
        ],
        tasks=[task],
    )
    result2 = cache.load_results(
        models=[
            model2,
        ],
        tasks=[task],
    )
    assert len(result1.model_results[0].task_results[0].scores["test"]) == 1
    assert len(result2.model_results[0].task_results[0].scores["test"]) == 2

    assert result1.model_results[0].task_results[0].get_score() == 0.01568
    assert result2.model_results[0].task_results[0].get_score() == 0.01035

    result1 = cache.load_results(
        models=[
            model1,
        ],
        tasks=[task],
        validate_and_filter=True,
    )
    result2 = cache.load_results(
        models=[
            model2,
        ],
        tasks=[task],
        validate_and_filter=True,
    )
    assert len(result1.model_results[0].task_results[0].scores["test"]) == 2
    assert len(result2.model_results[0].task_results[0].scores["test"]) == 2

    assert np.isnan(result1.model_results[0].task_results[0].get_score())
    assert result2.model_results[0].task_results[0].get_score() == 0.01035


def test_cache_validate_and_filter_without_tasks():
    cache = ResultCache(cache_path=test_cache_path)
    model = mteb.get_model_meta("mteb/baseline-random-encoder")

    all_tasks = cache.load_results(models=[model], validate_and_filter=True)
    task_names = sorted(
        task_result.task_name for task_result in all_tasks.model_results[0].task_results
    )
    assert "BelebeleRetrieval" in task_names

    by_name = cache.load_results(
        models=[model], tasks=task_names, validate_and_filter=True
    )
    assert all_tasks.to_dataframe().equals(by_name.to_dataframe())


@_skip_if_datasets_too_old
def test_experiment_with_empty_kwargs_is_the_default_run(tmp_path: Path):
    """Historical folders like `experiments/model_kwargs_{}` aren't separate runs."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    cache = mteb.ResultCache(tmp_path)
    tasks = [MockRetrievalTask(), MockMultilingualClusteringTask()]
    mteb.evaluate(model, tasks, cache=cache)

    # move one result into an experiment folder with only empty kwargs
    result_file = next(tmp_path.rglob(f"{tasks[1].metadata.name}.json"))
    revision_dir = result_file.parent
    experiment_dir = revision_dir / "experiments" / "model_kwargs_{}"
    experiment_dir.mkdir(parents=True)
    result_file.rename(experiment_dir / result_file.name)
    meta = json.loads((revision_dir / "model_meta.json").read_text())
    meta["experiment_kwargs"] = {"model_kwargs": {}}
    (experiment_dir / "model_meta.json").write_text(json.dumps(meta))

    results = cache.load_results(load_experiments=LoadExperimentEnum.MATCH_NAME)
    assert {r.experiment_name for r in results.model_results} == {None}

    df = results._to_results_df()
    assert set(df["_experiment_id"]) == {""}
    assert set(df["task_name"]) == {t.metadata.name for t in tasks}


def test_load_experiment_results(tmp_path: Path):
    """Test that results from an experiment can be loaded correctly."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockRetrievalTask()
    cache = mteb.ResultCache(tmp_path)
    mteb.evaluate(model, task, cache=cache)

    params_1 = {"a": "test"}
    params_2 = {"a": "test", "b": "test2"}
    model = mteb.get_model(
        "mteb/baseline-random-encoder",
        **params_1,
    )
    mteb.evaluate(model, task, cache=cache)

    model = mteb.get_model(
        "mteb/baseline-random-encoder",
        **params_2,
    )
    mteb.evaluate(model, task, cache=cache)

    # load without experiments - should only get the first result
    base_res = cache.load_results()
    assert len(base_res.model_results) == 1
    assert base_res.model_results[0].experiment_name is None

    base_res = cache.load_results(experiment_kwargs=[params_1, params_2])
    assert len(base_res.model_results) == 2

    # load all experiments
    experiment_res = cache.load_results(load_experiments=LoadExperimentEnum.MATCH_NAME)
    assert len(experiment_res.model_results) == 3

    # don't load experiments
    experiment_res = cache.load_results(
        load_experiments=LoadExperimentEnum.NO_EXPERIMENTS
    )
    assert len(experiment_res.model_results) == 1

    # load **only** specific experiment by kwargs
    only_named_experiment_res = cache.load_results(
        load_experiments=LoadExperimentEnum.MATCH_KWARGS,
        experiment_kwargs=params_1,
    )
    assert len(only_named_experiment_res.model_results) == 1
    assert only_named_experiment_res.model_results[0].experiment_name == "a_test"

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta],
        load_experiments=LoadExperimentEnum.MATCH_NAME,
        experiment_kwargs=params_1,
    )
    assert len(model_meta_res.model_results) == 1

    # load specific experiment with model meta filter
    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta.name],
        load_experiments=LoadExperimentEnum.MATCH_NAME,
        experiment_kwargs=params_2,
    )
    assert len(model_meta_res.model_results) == 1
    assert model_meta_res.model_results[0].experiment_name == "a_test__b_test2"

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta],
        load_experiments=LoadExperimentEnum.MATCH_KWARGS,
    )
    assert len(model_meta_res.model_results) == 1

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta],
        load_experiments=LoadExperimentEnum.NO_EXPERIMENTS,
    )
    assert len(model_meta_res.model_results) == 1

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta],
        load_experiments=LoadExperimentEnum.MATCH_KWARGS,
    )
    assert len(model_meta_res.model_results) == 1
    assert model_meta_res.model_results[0].experiment_name == "a_test__b_test2"

    # load experiments with model name filter
    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta.name],
        load_experiments=LoadExperimentEnum.MATCH_NAME,
    )
    assert len(model_meta_res.model_results) == 3

    # load specific experiment with model name filter
    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta.name],
        load_experiments=LoadExperimentEnum.MATCH_KWARGS,
        experiment_kwargs=[model.mteb_model_meta.experiment_kwargs],
    )
    assert len(model_meta_res.model_results) == 1
    assert model_meta_res.model_results[0].experiment_name == "a_test__b_test2"

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta],
        load_experiments=LoadExperimentEnum.MATCH_NAME,
    )
    assert len(model_meta_res.model_results) == 3

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta],
        load_experiments=LoadExperimentEnum.MATCH_KWARGS,
    )
    assert len(model_meta_res.model_results) == 1

    model_meta_res = cache.load_results(
        models=[model.mteb_model_meta.name],
        load_experiments=LoadExperimentEnum.MATCH_KWARGS,
    )
    assert len(model_meta_res.model_results) == 1

    model_meta_res = cache.load_results(
        experiment_kwargs=[model.mteb_model_meta.experiment_kwargs],
    )
    assert len(model_meta_res.model_results) == 1


def test_plain_revision_folder_without_model_meta_derives_from_path(
    tmp_path: Path,
) -> None:
    """A *plain* (non-experiment) revision folder without model_meta.json still resolves.

    `results/<model>/<revision>/` is unambiguous enough to derive
    model_name/revision from directly; model_meta falls back to the static
    MODEL_REGISTRY entry for that model_name.
    """
    revision_dir = (
        tmp_path / "results" / "sentence-transformers__all-MiniLM-L6-v2" / "some_rev"
    )
    revision_dir.mkdir(parents=True)
    # No model_meta.json here — only a task result file.
    (revision_dir / "SomeTask.json").write_text("{}", encoding="utf-8")

    meta = ResultCache._get_model_meta_from_path(revision_dir)
    assert meta is not None
    assert meta.name == "sentence-transformers/all-MiniLM-L6-v2"
    assert meta.revision == "some_rev"
    assert meta.experiment_name is None


def test_plain_run_under_experiments_directory(tmp_path: Path) -> None:
    cache = ResultCache(cache_path=tmp_path / "experiments" / "cache")
    meta = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
    _save_sts_result(cache, meta)
    cache.get_task_result_path("STS12", meta).with_name("model_meta.json").unlink()

    results = cache.load_results(require_model_meta=False)

    assert results.model_names == ["org/model"]
    experiment_dir = (
        cache.get_task_result_path("STS12", meta).parent / "experiments" / "a_test"
    )
    assert cache._get_model_meta_from_path(experiment_dir) is None


def test_plain_revision_folder_unregistered_model(tmp_path: Path) -> None:
    revision_dir = tmp_path / "results" / "totally__unregistered-model" / "some_rev"
    revision_dir.mkdir(parents=True)
    meta = ResultCache._get_model_meta_from_path(revision_dir)
    assert meta is not None
    assert meta.name == "totally/unregistered-model"
    assert meta.revision == "some_rev"


def _commit_all(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


def _setup_fake_remote(tmp_path: Path) -> tuple[Path, Path]:
    """Set up a fake remote git repository with initial commit."""
    cache_path = tmp_path / "cache"
    repo = cache_path / "remote"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@mteb.com")
    _git(repo, "config", "user.name", "MTEB Test")
    _git(
        repo,
        "remote",
        "add",
        "origin",
        "https://github.com/embeddings-benchmark/results",
    )
    (repo / "README.md").write_text("# MTEB Results\n", encoding="utf-8")
    _commit_all(repo, "Initial commit")
    return cache_path, repo


@pytest.fixture
def results_source(tmp_path: Path) -> tuple[ResultCache, str, str]:
    """An empty cache, a two-commit remote and its older revision."""
    _, source = _setup_fake_remote(tmp_path)
    old_revision = _git(source, "rev-parse", "HEAD")
    (source / "README.md").write_text("latest", encoding="utf-8")
    _commit_all(source, "Update results")
    # Git ignores --depth for local paths, so use a file URL.
    return ResultCache(tmp_path / "download"), source.as_uri(), old_revision


def test_download_from_remote_switches_to_older_revision(results_source):
    cache, remote, old_revision = results_source
    readme = cache.remote_repo_path / "README.md"

    for _ in range(2):
        cache.download_from_remote(remote)
        assert readme.read_text(encoding="utf-8") == "latest"
        cache.download_from_remote(remote, revision=old_revision)
        assert readme.read_text(encoding="utf-8") == "# MTEB Results\n"


@pytest.mark.parametrize(
    "revision",
    ["+HEAD:refs/heads/local-work", "HEAD:refs/heads/local-work", "--detach"],
)
def test_download_from_remote_rejects_refspecs_and_options(
    results_source, revision: str
):
    cache, remote, old_revision = results_source
    repo = cache.remote_repo_path
    _git(cache.cache_path, "clone", remote, str(repo))
    _git(repo, "branch", "local-work", old_revision)

    with pytest.raises(ValueError, match="Invalid revision"):
        cache.download_from_remote(remote, revision=revision)
    assert _git(repo, "rev-parse", "local-work") == old_revision


def test_download_from_remote_keeps_full_clone_and_branch(results_source):
    cache, remote, old_revision = results_source
    repo = cache.remote_repo_path
    _git(cache.cache_path, "clone", remote, str(repo))

    cache.download_from_remote(remote, revision=old_revision)
    assert _git(repo, "rev-parse", "--is-shallow-repository") == "false"
    cache.download_from_remote(remote, revision="main")
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def test_clear_cache_removes_downloaded_repository(results_source):
    cache, remote, _ = results_source
    cache.download_from_remote(remote)

    cache.clear_cache()
    assert not cache.cache_path.exists()


def test_download_from_remote_keeps_unpushed_submission_branch(results_source):
    cache, remote, old_revision = results_source
    repo = cache.remote_repo_path
    _git(cache.cache_path, "clone", remote, str(repo))
    _git(repo, "config", "user.email", "test@mteb.com")
    _git(repo, "config", "user.name", "MTEB Test")
    _git(repo, "checkout", "-b", "mteb-results-1", old_revision)
    submission = _git(repo, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "results")
    _git(repo, "reset", submission)

    cache.download_from_remote(remote)
    assert _git(repo, "rev-parse", "mteb-results-1") == submission
    assert (repo / "README.md").read_text(encoding="utf-8") == "latest"


def _setup_test_model_results(cache_path: Path) -> tuple[ModelMeta, list[str]]:
    """Generate test results by evaluating the baseline random encoder on a mock task."""
    cache = ResultCache(cache_path=cache_path)
    task = MockRetrievalTask()
    model = mteb.get_model("mteb/baseline-random-encoder")

    mteb.evaluate(model, task, cache=cache)

    model_meta = model.mteb_model_meta
    model_name_path = model_meta.model_name_as_path()
    revision = cast("str", model_meta.revision)
    model_dir = cache.cache_path / "results" / model_name_path / revision
    result_files = [
        result_file.name
        for result_file in model_dir.glob("*.json")
        if result_file.name != "model_meta.json"
    ]
    return model_meta, result_files


def test_submit_results_with_fake_remote(tmp_path: Path):
    """Comprehensive test for submit_results workflow: verifies file copying, commit creation, branch restoration, and pre-flight checks."""
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, result_files_copied = _setup_test_model_results(cache_path)

    revision = cast("str", test_model.revision)
    cache = ResultCache(cache_path=cache_path)

    # Avoid fetching from the remote so the test remains hermetic in CI.
    with patch.object(cache, "download_from_remote", return_value=None):
        # Verify whether pre-flight checks detect uncommitted changes (error path)
        unrelated_file = remote_path / "unrelated_staged_file.txt"
        unrelated_file.write_text(
            "This should not be committed with results", encoding="utf-8"
        )

        subprocess.run(
            ["git", "add", "unrelated_staged_file.txt"],
            cwd=remote_path,
            check=True,
            capture_output=True,
        )

        with pytest.raises(RuntimeError, match="uncommitted changes"):
            cache.submit_results(models=[test_model], create_pr=False)

        subprocess.run(
            ["git", "reset", "HEAD", "unrelated_staged_file.txt"],
            cwd=remote_path,
            check=True,
            capture_output=True,
        )
        unrelated_file.unlink()

        # Verify successful submission workflow
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            check=False,
            cwd=remote_path,
            capture_output=True,
            text=True,
        )
        original_branch = result.stdout.strip()
        assert original_branch == "main"

        result = cache.submit_results(models=[test_model], create_pr=False)

        assert result["status"] == "ready_for_submission"
        assert result["result_count"] == len(result_files_copied)
        commit_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            cwd=remote_path,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert commit_sha
        check = subprocess.run(
            ["git", "cat-file", "-t", commit_sha],
            check=False,
            cwd=remote_path,
            capture_output=True,
            text=True,
        )
        assert check.returncode == 0
        assert check.stdout.strip() == "commit"

        for filename in result_files_copied:
            check = subprocess.run(
                ["git", "ls-tree", "-r", "--name-only", commit_sha],
                check=False,
                cwd=remote_path,
                capture_output=True,
                text=True,
            )
            assert check.returncode == 0
            expected_path = f"{test_model.model_name_as_path()}/{revision}/{filename}"
            assert expected_path in check.stdout, (
                f"File {expected_path} not found in commit {commit_sha}"
            )

        expected_run_settings = (
            f"{test_model.model_name_as_path()}/{revision}/run_settings.jsonl"
        )
        assert expected_run_settings in check.stdout, (
            f"File {expected_run_settings} not found in commit {commit_sha}"
        )

        # For manual submission, verify we're on the submission branch with the commit
        result_after = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            check=False,
            cwd=remote_path,
            capture_output=True,
            text=True,
        )
        current_branch = result_after.stdout.strip()
        assert current_branch.startswith("mteb-results-"), (
            f"Should be on submission branch but got '{current_branch}'"
        )


def test_submit_results_only_given_tasks(tmp_path: Path):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, _ = _setup_test_model_results(cache_path)
    other_task = MockMultilingualClusteringTask()
    mteb.evaluate(
        mteb.get_model("mteb/baseline-random-encoder"),
        other_task,
        cache=ResultCache(cache_path=cache_path),
    )
    cache = ResultCache(cache_path=cache_path)

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(
            models=[test_model], tasks=[MockRetrievalTask()], create_pr=False
        )

    assert result["result_count"] == 1
    committed = _committed_files(remote_path)
    assert f"{MockRetrievalTask.metadata.name}.json" in committed
    assert f"{other_task.metadata.name}.json" not in committed


def test_submit_results_skips_submitted_results(tmp_path: Path):
    """Results already in the results repository are not submitted again"""
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, _ = _setup_test_model_results(cache_path)
    cache = ResultCache(cache_path=cache_path)
    remote_dir = _model_results_dir(cache.remote_results_path, test_model)
    shutil.copytree(
        cache.cache_path
        / "results"
        / remote_dir.relative_to(cache.remote_results_path),
        remote_dir,
    )
    _commit_all(remote_path, "Add results")

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(models=[test_model], create_pr=False)

    assert result["status"] == "no_changes"


def test_submit_results_skips_results_of_other_dataset_revision(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, _ = _setup_test_model_results(cache_path)
    cache = ResultCache(cache_path=cache_path)
    task_name = MockRetrievalTask.metadata.name
    local_file = (
        cache.cache_path
        / "results"
        / test_model.model_name_as_path()
        / cast("str", test_model.revision)
        / f"{task_name}.json"
    )

    remote_result = TaskResult.from_disk(local_file)
    remote_result.dataset_revision = "other-revision"
    remote_result.scores = {}
    remote_dir = _model_results_dir(cache.remote_results_path, test_model)
    remote_dir.mkdir(parents=True)
    remote_result.to_disk(remote_dir / f"{task_name}.json")
    _commit_all(remote_path, "Add results of another dataset revision")

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(models=[test_model], create_pr=False)

    assert result["status"] == "no_changes"
    assert "other-revision" in caplog.text


def test_submit_results_message(tmp_path: Path):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, _ = _setup_test_model_results(cache_path)
    cache = ResultCache(cache_path=cache_path)

    with (
        patch.object(cache, "download_from_remote", return_value=None),
        patch("mteb.cache.result_cache.check_pr_requirements"),
        patch(
            "mteb.cache.result_cache.handle_pr_creation_with_cleanup"
        ) as mock_create_pr,
    ):
        cache.submit_results(
            models=[test_model], create_pr=True, message="Add mock results"
        )

    commit_title = subprocess.run(
        ["git", "log", "-1", "--format=%s"],
        cwd=remote_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert commit_title == "Add mock results"
    assert mock_create_pr.call_args.kwargs["pr_title"] == "Add mock results"


def test_submit_results_create_pr_checks_requirements_first(tmp_path: Path):
    """A missing PR setup fails before the results repository is downloaded"""
    cache = ResultCache(cache_path=tmp_path)

    with (
        patch(
            "mteb._reversible_workflow.git_utils._is_package_available",
            return_value=False,
        ),
        patch.object(cache, "download_from_remote") as mock_download,
        pytest.raises(ImportError, match="PyGithub"),
    ):
        cache.submit_results(create_pr=True)

    mock_download.assert_not_called()


def test_copy_results_action_reverts_partial_copy_on_failure(tmp_path: Path):
    """CopyResultsAction is not undone by the workflow when it fails itself, so it has to revert its own copies"""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    copied, unmergeable = source_dir / "A.json", source_dir / "B.json"
    copied.write_text("{}", encoding="utf-8")
    unmergeable.write_text("{}", encoding="utf-8")

    model_meta = ModelMeta.create_empty(
        overwrites={"name": "org/model", "revision": "1"}
    )
    dest_dir = tmp_path / "remote" / model_meta.model_name_as_path() / "1"
    dest_dir.mkdir(parents=True)
    (dest_dir / "B.json").write_text("not a task result", encoding="utf-8")

    action = CopyResultsAction({model_meta: [copied, unmergeable]}, tmp_path / "remote")
    with pytest.raises(Exception):  # noqa: B017, PT011
        action.do()

    assert not (dest_dir / "A.json").exists()
    assert (dest_dir / "B.json").read_text(encoding="utf-8") == "not a task result"


def test_copy_results_action_counts_resumed_results_once(tmp_path: Path):
    """Submitting a resumed run should preserve its totals and phases."""
    model = MockSentenceTransformer()
    cache = ResultCache(tmp_path)
    task = MockMultilingualRetrievalTask().filter_eval_splits(["test"])
    subsets = task.hf_subsets
    task.hf_subsets = subsets[:1]
    first = mteb.evaluate(model, task, cache=None, co2_tracker=False)
    remote = cache.get_task_result_path(
        task.metadata.name, first.model_meta, remote=True
    )
    remote.parent.mkdir(parents=True)
    first.task_results[0].kg_co2_emissions = 0.05
    first.task_results[0].to_disk(remote)

    task.hf_subsets = subsets
    resumed = mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    local = cache.get_task_result_path(task.metadata.name, first.model_meta)
    CopyResultsAction({first.model_meta: [local]}, cache.remote_results_path).do()

    submitted = TaskResult.from_disk(remote)
    assert submitted.kg_co2_emissions == 0.05
    assert submitted.evaluation_time == resumed.task_results[0].evaluation_time
    assert submitted.evaluation_phases == resumed.task_results[0].evaluation_phases


def test_submit_results(tmp_path: Path):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, result_files_copied = _setup_test_model_results(cache_path)

    cache = ResultCache(cache_path=cache_path)

    with patch.object(cache, "download_from_remote", return_value=None):
        initial_result = cache.submit_results(models=[test_model], create_pr=False)
        assert initial_result["status"] == "ready_for_submission"
        assert initial_result["result_count"] > 0

        submission_branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=remote_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        commit_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            cwd=remote_path,
            capture_output=True,
            text=True,
        ).stdout.strip()
        check = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", commit_sha],
            check=True,
            cwd=remote_path,
            capture_output=True,
            text=True,
        )
        expected_run_settings = f"{test_model.model_name_as_path()}/{test_model.revision}/run_settings.jsonl"
        assert expected_run_settings in check.stdout, (
            f"File {expected_run_settings} not found in commit {commit_sha}"
        )

        # Merge submission branch back to main to simulate files being integrated
        subprocess.run(
            ["git", "checkout", "main"],
            cwd=remote_path,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "merge", submission_branch, "-m", "Integrate results"],
            cwd=remote_path,
            check=True,
            capture_output=True,
        )


def test_pr_creation_failure_cleans_up_branch(tmp_path: Path):
    """Verify that failed PR creation cleans up temporary branch and restores original branch."""
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, _ = _setup_test_model_results(cache_path)

    cache = ResultCache(cache_path=cache_path)
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        check=False,
        cwd=remote_path,
        capture_output=True,
        text=True,
    )
    original_branch = result.stdout.strip()

    # Avoid fetching from the remote so the test reliably reaches PR creation.
    # Mock _create_pull_request to fail.
    with (
        patch.object(cache, "download_from_remote", return_value=None),
        patch("mteb.cache.result_cache.check_pr_requirements"),
        patch(
            "mteb._reversible_workflow.git_utils.create_pull_request",
            side_effect=Exception("GitHub API error"),
        ),
        pytest.raises(Exception, match="GitHub API error"),
    ):
        cache.submit_results(models=[test_model], create_pr=True)

    # Verify user is back on original branch
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        check=False,
        cwd=remote_path,
        capture_output=True,
        text=True,
    )
    current_branch = result.stdout.strip()
    assert current_branch == original_branch, (
        f"Should be on original branch '{original_branch}' but got '{current_branch}'"
    )

    # Verify temporary branch was deleted (should not appear in branch list)
    result = subprocess.run(
        ["git", "branch"],
        check=False,
        cwd=remote_path,
        capture_output=True,
        text=True,
    )
    # Strip whitespace and the leading * (for current branch indicator)
    branches = [
        b.strip().lstrip("*").strip() for b in result.stdout.split("\n") if b.strip()
    ]
    # Should only have 'main' branch, no temporary branches
    assert all(not b.startswith("mteb-results-") for b in branches), (
        f"Temporary branch should be deleted but found: {branches}"
    )


def _setup_experiment_model_results(
    cache_path: Path, **kwargs: Any
) -> tuple[ModelMeta, list[str]]:
    """Generate experiment results by evaluating the baseline random encoder with experiment kwargs."""
    cache = ResultCache(cache_path=cache_path)
    task = MockRetrievalTask()
    model = mteb.get_model("mteb/baseline-random-encoder", **kwargs)
    mteb.evaluate(model, task, cache=cache)

    model_meta = model.mteb_model_meta
    revision = cast("str", model_meta.revision)
    experiment_name = cast("str", model_meta.experiment_name)
    model_dir = (
        cache.cache_path
        / "results"
        / model_meta.model_name_as_path()
        / revision
        / "experiments"
        / experiment_name
    )
    result_files = [
        f.name for f in model_dir.glob("*.json") if f.name != "model_meta.json"
    ]
    return model_meta, result_files


def _committed_files(remote_path: Path) -> str:
    commit_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=remote_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit_sha],
        cwd=remote_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_submit_results_experiments_only(tmp_path: Path):
    """Submit results for a model that only has experiment results (no base results)."""
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    test_model, result_files = _setup_experiment_model_results(cache_path, a="test")
    revision = cast("str", test_model.revision)
    experiment_name = cast("str", test_model.experiment_name)
    cache = ResultCache(cache_path=cache_path)

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(models=[test_model], create_pr=False)

    assert result["status"] == "ready_for_submission"
    assert result["result_count"] == len(result_files)

    committed = _committed_files(remote_path)
    for filename in result_files:
        expected = f"{test_model.model_name_as_path()}/{revision}/experiments/{experiment_name}/{filename}"
        assert expected in committed, f"{expected} not found in commit"


def _save_sts_result(
    cache: ResultCache,
    model_meta: ModelMeta,
    *,
    score: float = 0.5,
    task_name: str = "STS12",
) -> None:
    task_result = TaskResult(
        dataset_revision="rev",
        task_name=task_name,
        mteb_version="2.0.0",
        evaluation_time=1.0,
        scores={
            "test": [
                {"main_score": score, "hf_subset": "default", "languages": ["eng-Latn"]}
            ]
        },
    )
    cache.save_to_cache(task_result, model_meta)


@pytest.fixture
def overlapping_result_cache(tmp_path: Path) -> ResultCache:
    cache = ResultCache(cache_path=tmp_path)
    remote = ResultCache(cache_path=cache.remote_repo_path)
    model = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
    _save_sts_result(cache, model, score=0.9)
    remote_meta = model.model_copy(update={"contacts": ["remote"]})
    _save_sts_result(remote, remote_meta, score=0.5)
    return cache


def test_submit_current_revision_requires_full_coverage(
    overlapping_result_cache: ResultCache,
) -> None:
    cache = overlapping_result_cache
    model = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
    local = cache.get_task_result_path("STS12", model)
    remote = cache.get_task_result_path("STS12", model, remote=True)
    rerun = TaskResult.from_disk(local)
    rerun.dataset_revision = rerun.task.metadata.revision
    rerun.to_disk(local)

    previous = TaskResult.from_disk(remote)
    previous.scores["validation"] = previous.scores["test"]
    previous.to_disk(remote)
    assert not cache._get_unsubmitted_results([model])

    del previous.scores["validation"]
    previous.scores["test"][0]["languages"].append("deu-Latn")
    previous.to_disk(remote)
    assert not cache._get_unsubmitted_results([model])

    rerun.scores["test"][0]["languages"].append("deu-Latn")
    rerun.to_disk(local)
    selected = cache._get_unsubmitted_results([model])
    assert selected == {model: [local]}
    CopyResultsAction(selected, cache.remote_results_path).do()
    assert remote.read_bytes() == local.read_bytes()
    assert not cache._get_unsubmitted_results([model])


def test_overlapping_cache_results_prefer_local(
    overlapping_result_cache: ResultCache,
) -> None:
    (model_result,) = overlapping_result_cache.load_results().model_results
    assert model_result.model_meta.contacts is None

    assert [(task.task_name, task.get_score()) for task in model_result] == [
        ("STS12", 0.9)
    ]


@pytest.mark.parametrize("as_model_result", [False, True], ids=["benchmark", "model"])
def test_overlapping_cache_dataframe_keeps_local_score(
    overlapping_result_cache: ResultCache, as_model_result: bool
) -> None:
    results = overlapping_result_cache.load_results()
    result = results.model_results[0] if as_model_result else results
    df = result.to_dataframe(format="long", include_model_revision=True)

    assert df[["task_name", "score"]].to_dict("records") == [
        {"task_name": "STS12", "score": 0.9}
    ]


def test_overlapping_cache_results_deduplicate_renamed_tasks(tmp_path: Path) -> None:
    cache = ResultCache(cache_path=tmp_path)
    remote = ResultCache(cache_path=cache.remote_repo_path)
    model = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
    remote_result = TaskResult(
        dataset_revision="rev",
        task_name="EightTagsClustering",
        mteb_version="2.0.0",
        evaluation_time=1.0,
        scores={
            "test": [
                {"main_score": 0.5, "hf_subset": "default", "languages": ["pol-Latn"]}
            ]
        },
    )
    remote.save_to_cache(remote_result, model)

    local_path = cache.get_task_result_path("8TagsClustering", model)
    local_path.parent.mkdir(parents=True)
    remote_path = remote.get_task_result_path("EightTagsClustering", model)
    shutil.copyfile(
        remote_path.parent / "model_meta.json", local_path.parent / "model_meta.json"
    )
    local_path.write_text(
        json.dumps(
            {
                "mteb_dataset_name": "8TagsClustering",
                "mteb_version": "1.10.0",
                "dataset_revision": "rev",
                "test": {"main_score": 0.9},
            }
        ),
        encoding="utf-8",
    )

    (model_result,) = cache.load_results(validate_and_filter=True).model_results

    assert [(task.task_name, task.get_score()) for task in model_result] == [
        ("EightTagsClustering", 0.9)
    ]


def test_normalize_models_finds_model_whose_name_has_spaces(tmp_path: Path):
    """A model name with spaces is saved in a folder with underscores, and must still be found by its name."""
    cache = ResultCache(cache_path=tmp_path)
    meta = ModelMeta.create_empty(
        {"name": "org/model (embed_dim=512)", "revision": "rev"}
    )
    _save_sts_result(cache, meta)

    assert cache._normalize_models("org/model (embed_dim=512)") == [meta]


def test_submit_results_by_name_of_model_with_spaces(tmp_path: Path):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    cache = ResultCache(cache_path=cache_path)
    meta = ModelMeta.create_empty(
        {"name": "org/model (embed_dim=512)", "revision": "rev"}
    )
    _save_sts_result(cache, meta)

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(
            models=["org/model (embed_dim=512)"], create_pr=False
        )

    assert result["status"] == "ready_for_submission"
    assert result["result_count"] == 1
    assert "org__model_(embed_dim=512)/rev/STS12.json" in _committed_files(remote_path)


def _save_base_and_experiment_results(cache: ResultCache) -> None:
    base = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
    experiment = ModelMeta.create_empty(
        {"name": "org/model", "revision": "rev", "experiment_kwargs": {"a": "test"}}
    )
    _save_sts_result(cache, base)
    _save_sts_result(cache, experiment)


def test_submit_results_reuses_task_iterator_for_each_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    cache = ResultCache(cache_path=cache_path)
    _save_base_and_experiment_results(cache)
    other = ModelMeta.create_empty({"name": "org/other", "revision": "rev"})
    _save_sts_result(cache, other)

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(
            models=["org/model", "org/other"], tasks=iter([mteb.get_task("STS12")])
        )

    assert result["result_count"] == 2
    committed = _committed_files(remote_path)
    assert "org__model/rev/STS12.json" in committed
    assert "org__other/rev/STS12.json" in committed
    assert "1 experiment(s) with results that are not included" in caplog.text


@pytest.mark.parametrize("load_experiments", list(LoadExperimentEnum))
@pytest.mark.parametrize("as_model_meta", [False, True])
def test_submit_results_with_experiments(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    load_experiments: LoadExperimentEnum,
    as_model_meta: bool,
):
    if as_model_meta:
        # a ModelMeta with default kwargs only matches the experiments by name
        models = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
        includes_experiment = load_experiments is LoadExperimentEnum.MATCH_NAME
    else:
        models = None
        includes_experiment = load_experiments is not LoadExperimentEnum.NO_EXPERIMENTS
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    cache = ResultCache(cache_path=cache_path)
    _save_base_and_experiment_results(cache)

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(
            models, create_pr=False, load_experiments=load_experiments
        )

    committed = _committed_files(remote_path)
    commit_message = subprocess.run(
        ["git", "log", "-1", "--format=%B"],
        cwd=remote_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "org__model/rev/STS12.json" in committed
    if includes_experiment:
        assert result["result_count"] == 2
        assert "org__model/rev/experiments/a_test/STS12.json" in committed
        assert "(experiment: a_test)" in commit_message
        assert "not included in this submission" not in caplog.text
    else:
        assert result["result_count"] == 1
        assert "experiments/a_test" not in committed
        assert "1 experiment(s) with results that are not included" in caplog.text


@pytest.mark.parametrize("models", ["org/model", None])
def test_submit_results_of_model_run_only_as_experiment(
    tmp_path: Path, models: str | None
):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    cache = ResultCache(cache_path=cache_path)
    experiment = ModelMeta.create_empty(
        {"name": "org/model", "revision": "rev", "experiment_kwargs": {"a": "test"}}
    )
    _save_sts_result(cache, experiment)

    with patch.object(cache, "download_from_remote", return_value=None):
        result = cache.submit_results(
            models, create_pr=False, load_experiments="match_name"
        )

    assert result["result_count"] == 1
    assert "org__model/rev/experiments/a_test/STS12.json" in _committed_files(
        remote_path
    )


def test_submit_results_no_warning_when_experiments_are_in_remote(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    cache_path, remote_path = _setup_fake_remote(tmp_path)
    cache = ResultCache(cache_path=cache_path)
    _save_base_and_experiment_results(cache)
    experiment_dir = Path("org__model", "rev", "experiments", "a_test")
    shutil.copytree(
        cache.cache_path / "results" / experiment_dir,
        cache.remote_results_path / experiment_dir,
    )
    _commit_all(remote_path, "Add experiment results")

    with patch.object(cache, "download_from_remote", return_value=None):
        cache.submit_results(models=["org/model"], create_pr=False)

    assert "not included in this submission" not in caplog.text


def test_pr_title_and_body_include_experiment_name():
    base = ModelMeta.create_empty({"name": "org/model", "revision": "rev"})
    experiment = ModelMeta.create_empty(
        {"name": "org/model", "revision": "rev", "experiment_kwargs": {"a": "test"}}
    )
    models = [base, experiment]

    body = _prepare_pr_body(models, {m: [Path("STS12.json")] for m in models})

    assert "- **org/model** (revision: `rev`): 1 results" in body
    assert (
        '- **org/model** (revision: `rev`, experiment: `a_test`, kwargs: `{"a": "test"}`): 1 results'
        in body
    )
