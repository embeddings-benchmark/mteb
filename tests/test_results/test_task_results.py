import json
from pathlib import Path
from typing import Any

import pytest
import yaml

import mteb
from mteb import ResultCache
from mteb._hf_integration.eval_result_model import (
    HFEvalResultDataset,
)
from mteb.abstasks import AbsTask
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.results import TaskResult
from mteb.timing import PhaseTiming

pytestmark = pytest.mark.core

tests_folder = Path(__file__).parent.parent


class DummyTask(AbsTask):
    metadata = TaskMetadata(
        name="dummy_task",
        description="dummy task for testing",
        dataset={"revision": "1.0", "path": "dummy_dataset"},
        type="Classification",
        category="t2t",
        eval_langs={
            "en-de": ["eng-Latn", "deu-Latn"],
            "en-fr": ["eng-Latn", "fra-Latn"],
        },
        main_score="main_score",
        eval_splits=["train"],
        domains=[],
        reference="https://www.noreference.com",
        date=("2024-05-02", "2024-05-03"),
        task_subtypes=[],
        license="mit",
        annotations_creators="derived",
        dialect=[],
        bibtex_citation="",
        modalities=["text"],
        sample_creation="created",
        superseded_by="newer_task",
    )

    def evaluate(self, model, split: str = "test"):
        pass

    def _evaluate_subset(self, **kwargs: Any):
        pass

    def _calculate_descriptive_statistics_from_split(
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
    ) -> dict[str, float]:
        return {}


@pytest.fixture
def task_result():
    scores = {
        "train": {
            "en-de": {
                "main_score": 0.5,
            },
            "en-fr": {
                "main_score": 0.6,
            },
        },
    }

    evaluation_time = 100

    return TaskResult.from_task_results(
        task=DummyTask(),
        scores=scores,
        evaluation_time=evaluation_time,
    )


def test_task_results_get_score(task_result: TaskResult):
    """Test TaskResult class (this is the same as the example in the docstring)"""
    assert task_result.get_score() == 0.55
    assert task_result.get_score(languages=["eng"]) == 0.55
    assert task_result.get_score(languages=["fra"]) == 0.6


def test_task_results_get_score_scripts():
    task_result = TaskResult.from_validated(
        task_name="dummy_task",
        dataset_revision="1.0",
        mteb_version="2.0.0",
        evaluation_time=1.0,
        scores={
            "test": [
                {"hf_subset": "srp-Cyrl", "languages": ["srp-Cyrl"], "main_score": 0.2},
                {"hf_subset": "srp-Latn", "languages": ["srp-Latn"], "main_score": 0.8},
            ]
        },
    )
    assert task_result.get_score(scripts=["Cyrl"]) == 0.2
    assert task_result.get_score(scripts=["Latn"]) == 0.8
    assert task_result.get_score(scripts=["Cyrl", "Latn"]) == 0.5
    assert task_result.get_score(languages=["srp"], scripts=["Latn"]) == 0.8


def test_task_results_to_dict(task_result: TaskResult):
    mteb_ver = mteb.__version__
    dict_repr = {
        "dataset_id": "dummy_dataset",
        "dataset_revision": "1.0",
        "task_name": "dummy_task",
        "mteb_version": mteb_ver,
        "evaluation_time": 100.0,
        "evaluation_phases": None,
        "date": None,
        "kg_co2_emissions": None,
        "scores": {
            "train": [
                {
                    "main_score": 0.5,
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                    "mteb_version": mteb_ver,
                },
                {
                    "main_score": 0.6,
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                    "mteb_version": mteb_ver,
                },
            ]
        },
    }
    assert task_result.to_dict() == dict_repr


def test_task_results_validate_and_filter():
    scores = {
        "train": {
            "en-de": {
                "main_score": 0.5,
            },
            "en-fr": {
                "main_score": 0.6,
            },
        },
        "test": {
            "en-de": {
                "main_score": 0.3,
            },
            "en-fr": {
                "main_score": 0.4,
            },
        },
    }

    evaluation_time = 100

    res = TaskResult.from_task_results(
        task=DummyTask(), scores=scores, evaluation_time=evaluation_time
    )

    task = DummyTask()
    task._eval_splits = ["train", "test"]
    res1 = res.validate_and_filter_scores(task=task)

    assert res1.scores.keys() == {"train", "test"}
    assert res1.get_score() == (0.5 + 0.6 + 0.3 + 0.4) / 4

    task._eval_splits = ["test"]
    res2 = res.validate_and_filter_scores(task=task)
    assert res2.scores.keys() == {"test"}
    assert res2.get_score() == (0.3 + 0.4) / 2  # only test scores

    task.hf_subsets = ["en-de"]
    task._eval_splits = ["train", "test"]
    res3 = res.validate_and_filter_scores(task=task)
    assert res3.scores.keys() == {"train", "test"}
    assert res3.get_score() == (0.5 + 0.3) / 2  # only en-de scores


def test_per_subset_mteb_version(task_result: TaskResult):
    """Test that each subset score dict includes mteb_version."""
    mteb_ver = mteb.__version__
    for split_scores in task_result.scores.values():
        for subset_scores in split_scores:
            assert "mteb_version" in subset_scores
            assert subset_scores["mteb_version"] == mteb_ver


def test_merge_across_mteb_versions():
    """Test that results from different MTEB versions can be merged."""
    existing = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="2.12.4",
        scores={
            "train": [
                {
                    "main_score": 0.5,
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                    "mteb_version": "2.12.4",
                },
            ]
        },
        evaluation_time=50,
        kg_co2_emissions=0.05,
    )

    new = TaskResult(
        dataset_id="dummy_dataset",
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="2.20.1",
        scores={
            "train": [
                {
                    "main_score": 0.6,
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                    "mteb_version": "2.20.1",
                },
            ]
        },
        evaluation_time=60,
        kg_co2_emissions=0.02,
    )

    assert existing.is_mergeable(new)
    merged = existing.merge(new)
    assert merged.dataset_id == "dummy_dataset"

    # Both subsets should be present
    assert len(merged.scores["train"]) == 2
    subsets = {s["hf_subset"]: s for s in merged.scores["train"]}
    assert subsets["en-de"]["mteb_version"] == "2.12.4"
    assert subsets["en-fr"]["mteb_version"] == "2.20.1"

    # Top-level version should be a range when subsets differ
    assert merged.mteb_version == "2.12.4-2.20.1"

    # Verify that CO2 emissions are summed when both are present
    assert merged.kg_co2_emissions == pytest.approx(0.07)


@pytest.mark.parametrize("version", ["1.6.36", None])
def test_historic_version_round_trip(tmp_path: Path, version: str | None):
    source = tests_folder / "historic_results" / "ArxivClassification.json"
    data = json.loads(source.read_bytes())
    if version is None:
        del data["mteb_version"]
    path = tmp_path / source.name
    path.write_text(json.dumps(data), encoding="utf-8")

    TaskResult.from_disk(path).to_disk(path)
    loaded = TaskResult.from_disk(path)
    assert loaded.mteb_version == version
    assert loaded.scores["test"][0]["mteb_version"] == version


@pytest.mark.parametrize("per_subset", [True, False])
def test_merge_saved_legacy_version_placeholder(tmp_path: Path, per_subset: bool):
    source = tests_folder / "historic_results" / "Banking77Classification.json"
    data = json.loads(source.read_bytes())
    data["mteb_version"] = "mteb version not available"
    if per_subset:
        data["scores"]["test"][0]["mteb_version"] = data["mteb_version"]
    path = tmp_path / source.name
    path.write_text(json.dumps(data), encoding="utf-8")
    old = TaskResult.from_disk(path)
    assert old.mteb_version is None
    assert TaskResult.from_disk(path, only_main_score=True).mteb_version is None
    new = TaskResult.from_disk(source)
    new.scores = {"dev": new.scores["test"]}

    merged = old.merge(new)
    assert merged.mteb_version == new.mteb_version
    assert merged.scores["test"][0].get("mteb_version") is None


def test_merge_without_per_subset_version():
    """Test merging old results that lack per-subset mteb_version."""
    existing = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="2.12.4",
        scores={
            "train": [
                {
                    "main_score": 0.5,
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                },
            ]
        },
        evaluation_time=50,
        kg_co2_emissions=0.05,
    )

    new = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="2.20.1",
        scores={
            "train": [
                {
                    "main_score": 0.6,
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                    "mteb_version": "2.20.1",
                },
            ]
        },
        evaluation_time=60,
        kg_co2_emissions=None,
    )

    merged = existing.merge(new)
    # Old subset has no per-subset version — backfilled from top-level
    subsets = {s["hf_subset"]: s for s in merged.scores["train"]}
    assert subsets["en-de"]["mteb_version"] == "2.12.4"
    assert subsets["en-fr"]["mteb_version"] == "2.20.1"

    # Top-level should be a range across all subset versions
    assert merged.mteb_version == "2.12.4-2.20.1"

    # Verify that CO2 emissions are merged when one of them is present
    assert merged.kg_co2_emissions == pytest.approx(0.05)


@pytest.mark.parametrize(
    "path", list((tests_folder / "historic_results").glob("*.json"))
)
def test_mteb_results_from_historic(path: Path):
    mteb_result = TaskResult.from_disk(path, load_historic_data=True)
    assert isinstance(mteb_result, TaskResult)


@pytest.mark.parametrize(
    "path", list((tests_folder / "historic_results").glob("*.json"))
)
def test_from_disk_only_main_score_matches_slow_path_for_historic(path: Path):
    """`from_disk(..., only_main_score=True)` falls back to the old format for pre-1.11.0 files.

    These historic files have none of the current format's top-level fields, so the fast path
    must raise and fall back to `from_disk(path).only_main_score()`, giving the same result.
    """
    fast = TaskResult.from_disk(path, only_main_score=True)
    slow = TaskResult.from_disk(path).only_main_score()
    assert fast.to_dict() == slow.to_dict()


def test_from_disk_only_main_score_matches_slow_path_for_current_format(
    tmp_path: Path,
):
    """The fast path in `from_disk(..., only_main_score=True)` must agree with the slow path."""
    result = TaskResult(
        dataset_id="dummy_dataset",
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="2.27.0",
        scores={
            "train": [
                {
                    "main_score": 0.5,
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                    "accuracy": 0.5,
                    "f1": 0.4,
                },
                {
                    "main_score": None,
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                },
            ]
        },
        evaluation_time=50,
        kg_co2_emissions=0.1,
    )
    path = tmp_path / "result.json"
    result.to_disk(path)

    fast = TaskResult.from_disk(path, only_main_score=True)
    slow = TaskResult.from_disk(path).only_main_score()
    assert fast.to_dict() == slow.to_dict()
    assert fast.scores["train"][0]["hf_subset"] == "en-de"
    assert "accuracy" not in fast.scores["train"][0]


def test_from_disk_with_multiversion_range(tmp_path: Path):
    """Loading a TaskResult whose top-level mteb_version is a range (e.g. "2.12.16-2.15.4") should succeed.

    Regression test for https://github.com/embeddings-benchmark/mteb/issues/4830.
    """
    result = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="2.12.16-2.15.4",
        scores={
            "train": [
                {
                    "main_score": 0.5,
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                    "mteb_version": "2.12.16",
                },
                {
                    "main_score": 0.6,
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                    "mteb_version": "2.15.4",
                },
            ]
        },
        evaluation_time=50,
    )
    path = tmp_path / "result.json"
    result.to_disk(path)

    loaded = TaskResult.from_disk(path)
    assert loaded.mteb_version == "2.12.16-2.15.4"


def test_to_hf_result(mock_mteb_cache: ResultCache, tmp_path: Path):
    task_name = "Banking77Classification"
    task = mteb.get_task(task_name)
    task_metadata = task.metadata
    (model_result,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=[task_name]
    )
    user_name = "test_user"
    task_result = model_result.task_results[0]
    hf_results = task_result._to_hf_benchmark_result(user_name)
    assert len(hf_results) == 2

    assert hf_results[-1].dataset.task_id == task_name
    assert hf_results[0].dataset == HFEvalResultDataset(
        id=task_metadata.dataset["path"],
        task_id=f"{task_name}_default_test",
        revision=task_result.dataset_revision,
    )

    hf_result = hf_results[-1]
    assert hf_result.dataset == HFEvalResultDataset(
        id=task_metadata.dataset["path"],
        task_id=task_name,
        revision=task_result.dataset_revision,
    )
    assert hf_result.value == 1.2532
    assert hf_result.source.user == user_name

    assert (
        hf_results.to_yaml()
        == """- dataset:
    id: mteb/banking77
    task_id: Banking77Classification_default_test
    revision: 0fd18e25b25c072e09e0d92ab615fda904d66300
  value: 1.2532
  notes: Obtained using MTEB v2.4.2
  source:
    url: https://github.com/embeddings-benchmark/mteb/
    name: Obtained using MTEB v2.4.2
    user: test_user
- dataset:
    id: mteb/banking77
    task_id: Banking77Classification
    revision: 0fd18e25b25c072e09e0d92ab615fda904d66300
  value: 1.2532
  notes: Obtained using MTEB v2.4.2
  source:
    url: https://github.com/embeddings-benchmark/mteb/
    name: Obtained using MTEB v2.4.2
    user: test_user
"""
    )

    benchmark = mteb.Benchmark(
        name="MockBenchmark", tasks=[task], benchmark_hf_repo="org/benchmark"
    )

    model_result._write_hf_results(tmp_path, user=user_name, benchmark=benchmark)
    benchmark_results = yaml.safe_load((tmp_path / "MockBenchmark.yaml").read_text())
    assert benchmark_results[0]["value"] == hf_result.value


@pytest.mark.parametrize(
    ("revision", "expected"),
    [("a" * 40, "a" * 40), ("dataset revision not available", None)],
)
def test_hf_export_uses_evaluated_revision(
    mock_mteb_cache: ResultCache, revision: str, expected: str | None
) -> None:
    (model,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=["Banking77Classification"]
    )
    (result,) = model.task_results
    cached = result.model_copy(
        update={"dataset_id": "original/banking77", "dataset_revision": revision}
    )

    entries = yaml.safe_load(cached._to_hf_benchmark_result().to_yaml())

    assert len(entries) == 2
    for entry in entries:
        assert entry["dataset"]["id"] == "original/banking77"
        assert entry["dataset"].get("revision") == expected
    with pytest.warns(DeprecationWarning, match="HF deprecated"):
        (legacy,) = cached.get_hf_eval_results()
    assert legacy.dataset_type == "original/banking77"
    assert legacy.dataset_revision == expected


def test_hf_export_omits_unverified_revision(mock_mteb_cache: ResultCache) -> None:
    (model,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=["BelebeleRetrieval"]
    )
    (result,) = model.task_results
    assert result.dataset_id is None
    assert result.dataset_revision.startswith("75b39939")

    entries = yaml.safe_load(result._to_hf_benchmark_result().to_yaml())
    assert entries
    for entry in entries:
        assert entry["dataset"]["id"] == "mteb/belebele"
        assert "revision" not in entry["dataset"]
    with pytest.warns(DeprecationWarning, match="HF deprecated"):
        legacy = result.get_hf_eval_results()
    assert all(entry.dataset_revision is None for entry in legacy)


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_hf_export_skips_missing_subset_scores(
    mock_mteb_cache: ResultCache, missing: float | None
) -> None:
    task_name = "CataloniaTweetClassification"
    (model,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=[task_name], include_remote=False
    )
    (result,) = model.task_results
    first, second = result.scores["test"]
    result.scores["test"] = [
        {**first, "main_score": missing},
        {**second, "main_score": 0.0},
    ]

    entries = result._to_hf_benchmark_result()

    assert {entry.dataset.task_id: entry.value for entry in entries.root} == {
        f"{task_name}_{second['hf_subset']}_test": 0.0,
        f"{task_name}_spanish_validation": 33.3102,
        f"{task_name}_catalan_validation": 33.8905,
    }


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_hf_export_omits_total_with_invalid_extra_split(
    mock_mteb_cache: ResultCache, missing: float | None
) -> None:
    task_name = "Banking77Classification"
    (model,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=[task_name]
    )
    (result,) = model.task_results
    result.scores["validation"] = [{**result.scores["test"][0], "main_score": missing}]

    entries = result._to_hf_benchmark_result()

    assert [entry.dataset.task_id for entry in entries.root] == [
        f"{task_name}_default_test"
    ]


def test_hf_export_skips_task_file_without_scores(
    mock_mteb_cache: ResultCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_name = "Banking77Classification"
    (model,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=[task_name]
    )
    scores = model.task_results[0].scores["test"]
    scores[0] = {**scores[0], "main_score": float("nan")}

    model._write_hf_results(tmp_path)

    assert not (tmp_path / f"{task_name}.yaml").exists()
    monkeypatch.setattr(
        "huggingface_hub.upload_folder", lambda **kwargs: pytest.fail("Empty upload")
    )
    model.push_model_results()


@pytest.mark.parametrize("complete", [False, True], ids=["partial", "complete"])
def test_to_hf_result_requires_full_split_subset_coverage(
    mock_mteb_cache: ResultCache, complete: bool
):
    task_name = "CataloniaTweetClassification"
    (model_result,) = mock_mteb_cache.load_results(
        models=["mteb/baseline-random-encoder"], tasks=[task_name], include_remote=False
    )
    (task_result,) = model_result.task_results
    expected = {
        f"{task_name}_spanish_validation": 33.3102,
        f"{task_name}_catalan_test": 33.9453,
    }
    if complete:
        expected.update(
            {
                f"{task_name}_catalan_validation": 33.8905,
                f"{task_name}_spanish_test": 33.7946,
                task_name: 33.73515,
            }
        )
    else:
        subsets = {"validation": "spanish", "test": "catalan"}
        task_result = task_result.model_copy(
            update={
                "scores": {
                    split: [s for s in scores if s["hf_subset"] == subsets[split]]
                    for split, scores in task_result.scores.items()
                }
            }
        )

    assert {
        result.dataset.task_id: result.value
        for result in task_result._to_hf_benchmark_result().root
    } == pytest.approx(expected)


def test_task_result_timings():
    """Test that TaskResult.plot_evaluation_phases correctly loads evaluation_phases and supports plotting."""

    phases: list[PhaseTiming] = [
        {
            "name": "load data",
            "start": 0.0,
            "end": 1.5,
            "split": "test",
            "subset": "en",
        },
        {"name": "encode", "start": 1.5, "end": 4.5, "split": "test", "subset": "en"},
    ]

    task_result = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="1.0.0",
        scores={},
        evaluation_time=4.5,
        evaluation_phases=phases,
    )

    plot_output = task_result.plot_evaluation_phases()
    assert "load data" in plot_output
    assert "encode" in plot_output
    assert "3.0s" in plot_output  # duration of encode phase is 4.5 - 1.5 = 3.0s


def test_merge_evaluation_phases() -> None:
    """Test that TaskResult.merge() correctly concatenates evaluation_phases with proper offset and sums evaluation_time."""
    phases1: list[PhaseTiming] = [
        {
            "name": "load data",
            "start": 0.0,
            "end": 1.5,
            "split": "test",
            "subset": "en",
        },
        {"name": "encode", "start": 1.5, "end": 4.5, "split": "test", "subset": "en"},
    ]
    phases2: list[PhaseTiming] = [
        {
            "name": "load data",
            "start": 0.0,
            "end": 2.0,
            "split": "test",
            "subset": "fr",
        },
        {"name": "encode", "start": 2.0, "end": 6.0, "split": "test", "subset": "fr"},
    ]

    task_result1 = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="1.0.0",
        scores={},
        evaluation_time=5.0,
        evaluation_phases=phases1,
    )

    task_result2 = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="1.0.0",
        scores={},
        evaluation_time=8.0,
        evaluation_phases=phases2,
    )

    merged = task_result1.merge(task_result2)

    assert merged.evaluation_time == 13.0
    assert merged.evaluation_phases is not None
    # The second set of phases should be offset by task_result1.evaluation_time (5.0s)
    assert merged.evaluation_phases == [
        {
            "name": "load data",
            "start": 0.0,
            "end": 1.5,
            "split": "test",
            "subset": "en",
        },
        {
            "name": "encode",
            "start": 1.5,
            "end": 4.5,
            "split": "test",
            "subset": "en",
        },
        {
            "name": "load data",
            "start": 5.0,
            "end": 7.0,
            "split": "test",
            "subset": "fr",
        },
        {
            "name": "encode",
            "start": 7.0,
            "end": 11.0,
            "split": "test",
            "subset": "fr",
        },
    ]

    # Also test merging where evaluation_time is None on the first result
    task_result_no_time = TaskResult(
        dataset_revision="1.0",
        task_name="dummy_task",
        mteb_version="1.0.0",
        scores={},
        evaluation_time=None,
        evaluation_phases=phases1,
    )
    merged_fallback = task_result_no_time.merge(task_result2)
    assert merged_fallback.evaluation_time == 8.0
    assert merged_fallback.evaluation_phases == [
        {
            "name": "load data",
            "start": 0.0,
            "end": 1.5,
            "split": "test",
            "subset": "en",
        },
        {
            "name": "encode",
            "start": 1.5,
            "end": 4.5,
            "split": "test",
            "subset": "en",
        },
        {
            "name": "load data",
            "start": 4.5,
            "end": 6.5,
            "split": "test",
            "subset": "fr",
        },
        {
            "name": "encode",
            "start": 6.5,
            "end": 10.5,
            "split": "test",
            "subset": "fr",
        },
    ]


def test_get_score_fast_ignores_none_in_unselected_subsets():
    task_result = TaskResult.from_validated(
        task_name="dummy_task",
        dataset_revision="1.0",
        mteb_version="2.0.0",
        evaluation_time=1.0,
        scores={
            "test": [
                {
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                    "main_score": 0.5,
                },
                {
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                    "main_score": None,
                },
            ]
        },
    )

    assert task_result._get_score_fast(subsets=["en-de"]) == pytest.approx(0.5)
    assert task_result._get_score_fast(languages=["deu"]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Missing main score for subset: en-fr"):
        task_result._get_score_fast(subsets=["en-fr"])
    with pytest.raises(ValueError, match="Missing main score for subset: en-fr"):
        task_result._get_score_fast(languages=["fra"])


def test_get_score_fast_accepts_subset_iterator(task_result: TaskResult):
    subset_iter = (s for s in ["en-fr", "en-de"])
    assert task_result._get_score_fast(subsets=subset_iter) == pytest.approx(0.55)


def test_get_score_fast_empty_subsets_raises(task_result: TaskResult):
    with pytest.raises(ValueError, match="No splits had scores"):
        task_result._get_score_fast(subsets=[])
