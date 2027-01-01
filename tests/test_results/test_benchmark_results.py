"""Tests for the BenchmarkResult class"""

import json
import os
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from packaging.version import Version

import mteb
from mteb import Benchmark
from mteb.cache import ResultCache
from mteb.cli.generate_model_card import generate_model_card
from mteb.models import ModelMeta
from mteb.results import BenchmarkResults, ModelResult, TaskResult
from tests.conftest import _skip_if_datasets_too_old

_POLARS_TOO_OLD = Version(pl.__version__) < Version("1.40.0")


@pytest.fixture
def cache_path() -> Path:
    tests_path = Path(__file__).parent.parent / "mock_mteb_cache"

    os.environ["MTEB_CACHE"] = str(tests_path)
    return tests_path


@pytest.fixture
def benchmark_results(cache_path: Path) -> BenchmarkResults:
    return mteb.load_results(download_latest=False, require_model_meta=False)


@pytest.mark.core
def test_indexing(benchmark_results: BenchmarkResults) -> None:
    model_res = benchmark_results.model_results[0]
    assert isinstance(model_res, ModelResult), (
        "indexing into the list should return a ModelResult"
    )


@pytest.mark.core
def test_select_models_rejects_single_string(
    benchmark_results: BenchmarkResults,
) -> None:
    with pytest.raises(TypeError, match="`names` must be a list of strings"):
        benchmark_results.select_models("sentence-transformers/all-MiniLM-L6-v2")
    with pytest.raises(TypeError, match="`revisions` must be a list of strings"):
        benchmark_results.select_models(["a", "b"], revisions="ab")


@pytest.mark.core
def test_select_models(benchmark_results: BenchmarkResults) -> None:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    bench_res = benchmark_results.select_models([model_name])
    assert isinstance(bench_res, BenchmarkResults)
    assert isinstance(bench_res[0], ModelResult)
    assert len(bench_res.model_results) > 1  # multiple revisions
    assert bench_res[0].model_name == model_name

    # with revision
    model_meta = mteb.get_model_meta(model_name)
    bench_res = benchmark_results.select_models(
        names=[model_name],
        revisions=[model_meta.revision],
    )
    assert bench_res[0].model_name == model_name
    assert bench_res[0].model_revision == model_meta.revision
    assert len(bench_res.model_results) == 1  # only one revision

    # with model_meta
    model_meta = mteb.get_model_meta(model_name)
    bench_res = benchmark_results.select_models(
        names=[model_meta],
    )
    assert bench_res[0].model_name == model_name
    assert bench_res[0].model_revision == model_meta.revision
    assert len(bench_res.model_results) == 1  # only one revision


@pytest.mark.core
@pytest.mark.parametrize("by_name", [True, False])
def test_select_tasks(benchmark_results: BenchmarkResults, by_name: bool) -> None:
    tasks = ["STS12"] if by_name else [mteb.get_task("STS12")]
    bench_res = benchmark_results.select_tasks(tasks=tasks)
    task_names = bench_res.task_names
    assert isinstance(task_names, list)
    assert len(task_names) == 1
    assert task_names[0] == "STS12"


@pytest.mark.core
def test_select_tasks_preserves_shared_subsets(cache_path: Path) -> None:
    from mteb.mocks.mock_tasks.clustering import MockMultilingualClusteringTask

    results = ResultCache(cache_path).load_results(
        tasks=[MockMultilingualClusteringTask()]
    )
    eng = MockMultilingualClusteringTask().filter_languages(["eng"])
    fra = MockMultilingualClusteringTask().filter_languages(["fra"])

    selected = results.select_tasks([eng, fra, eng])

    (task_result,) = selected.model_results[0].task_results
    assert sorted(score["hf_subset"] for score in task_result.scores["test"]) == [
        "eng",
        "fra",
    ]


@pytest.mark.core
def test_select_tasks_preserves_split_subset_pairs(
    benchmark_results: BenchmarkResults,
) -> None:
    results = benchmark_results.select_models(["mteb/baseline-random-encoder"])
    name = "CataloniaTweetClassification"
    spanish = mteb.get_task(name, eval_splits=["test"], hf_subsets=["spanish"])
    catalan = mteb.get_task(name, eval_splits=["validation"], hf_subsets=["catalan"])

    selected = results.select_tasks([spanish, catalan])

    (task_result,) = selected.model_results[0].task_results
    assert {
        split: [score["hf_subset"] for score in scores]
        for split, scores in task_result.scores.items()
    } == {"test": ["spanish"], "validation": ["catalan"]}


@pytest.mark.core
def test_select_tasks_rejects_single_string(
    benchmark_results: BenchmarkResults,
) -> None:
    with pytest.raises(TypeError, match="`tasks` must be a list of strings"):
        benchmark_results.select_tasks("STS12")


def test_select_tasks_preserves_model_meta(tmp_path: Path) -> None:
    """`select_tasks` must not drop `model_meta` (and with it, experiment identity).

    Regression test: `select_tasks`/`_filter_tasks` reconstructed a new
    `ModelResult` via `model_construct` without passing `model_meta`
    through, silently dropping any experiment row's `experiment_kwargs`.
    """
    from mteb.mocks.mock_tasks import MockRetrievalTask

    model_name = "mteb/baseline-random-encoder"
    task = MockRetrievalTask()
    cache = mteb.ResultCache(tmp_path)

    model = mteb.get_model(model_name, a="test")
    mteb.evaluate(model, task, cache=cache)

    from mteb.cache import LoadExperimentEnum

    results = cache.load_results(load_experiments=LoadExperimentEnum.MATCH_NAME)
    model_res = results.model_results[0]
    assert model_res.model_meta is not None
    assert model_res.model_meta.experiment_kwargs == {"a": "test"}

    filtered = model_res.select_tasks([task])
    assert filtered.model_meta is not None
    assert filtered.model_meta.experiment_kwargs == {"a": "test"}


@pytest.mark.core
def test_join_revisions(benchmark_results: BenchmarkResults) -> None:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    bench_res = benchmark_results.select_models([model_name])

    assert len(bench_res.model_revisions) == 2, (
        "There should only be two revisions for this model in the mock cache"
    )

    bench_res = bench_res.join_revisions()
    assert isinstance(bench_res, BenchmarkResults)
    assert len(bench_res.model_revisions) == 1
    revision = bench_res.model_revisions[0]["revision"]
    assert revision == mteb.get_model_meta(model_name).revision


@_skip_if_datasets_too_old
def test_to_dataset_matches_pre_agg_df() -> None:
    """`_to_dataset` (built via `_build_pl_df`) must produce the same rows as the pandas
    `_build_pre_agg_df` path it replaced.

    Covers a null score, a NaN score (as `validate_and_filter_scores` inserts for a missing
    subset -- must come out as null, not a literal NaN, matching the old pandas round-trip),
    multiple splits/subsets with different languages, and an `experiments` struct that folds
    in an `embed_dim` override. Regression test for the `_build_pl_df` /
    `TaskResult._long_columns` / `ModelResult._long_columns` split.
    """

    def task_result(main_scores: tuple[float | None, float | None]) -> TaskResult:
        return TaskResult(
            task_name="SciFact",
            dataset_revision="1",
            mteb_version="2.27.0",
            evaluation_time=1.0,
            scores={
                "train": [
                    {
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                        "main_score": 0.5,
                    }
                ],
                "test": [
                    {
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                        "main_score": main_scores[0],
                    },
                    {
                        "hf_subset": "other",
                        "languages": ["eng-Latn", "fra-Latn"],
                        "main_score": main_scores[1],
                    },
                ],
            },
        )

    model_meta = ModelMeta(
        name="unregistered/test-model",
        revision="test",
        release_date=None,
        languages=None,
        loader=None,
        n_parameters=None,
        memory_usage_mb=None,
        max_tokens=None,
        embed_dim=256,
        license=None,
        open_weights=None,
        public_training_code=None,
        public_training_data=None,
        framework=[],
        similarity_fn_name=None,
        use_instructions=None,
        training_datasets=None,
        experiment_kwargs={"vector_type": "single_vector"},
    )
    bench = BenchmarkResults(
        model_results=[
            ModelResult(
                model_meta=mteb.get_model_meta(
                    "mteb/baseline-random-encoder"
                ).model_copy(update={"revision": "2"}),
                task_results=[task_result((0.7, None))],
            ),
            ModelResult(
                model_meta=model_meta,
                task_results=[task_result((0.6, float("nan")))],
            ),
        ]
    )

    pl_new = bench._to_dataset().to_polars()
    pl_old = pl.from_pandas(bench._build_pre_agg_df(include_model_revision=True))

    # The NaN score must come out as an actual null, not a literal NaN.
    assert pl_new["score"].is_nan().sum() == 0
    assert pl_new["score"].null_count() == 2

    key_columns = ["model_name", "model_revision", "task_name", "split", "subset"]

    def _canonical_experiments(exp: object) -> str | None:
        """Canonicalize `experiments`, whichever of the two formats it's in.

        `_to_dataset` stores it as a JSON string, `_build_pre_agg_df` as a dict/struct
        (see `BenchmarkResults._build_pl_df`). Both are re-dumped with sorted keys so
        the two paths compare equal regardless of key order or representation.
        """
        if not exp:
            return None
        parsed = json.loads(exp) if isinstance(exp, str) else dict(exp)
        clean = {k: v for k, v in parsed.items() if v is not None}
        return json.dumps(clean, sort_keys=True, default=str) if clean else None

    def normalize(df: pl.DataFrame) -> list[dict]:
        df = df.with_columns(
            pl.col(c).cast(pl.String)
            for c in df.columns
            if df.schema[c] == pl.Categorical
        )
        df = df.with_columns(pl.col("score").fill_nan(None))
        df = df.with_columns(
            pl.col("experiments").map_elements(
                _canonical_experiments, return_dtype=pl.String
            )
        )
        df = df.with_columns(pl.col("language").list.sort())
        return df.sort(key_columns).to_dicts()

    new_rows = normalize(pl_new)
    old_rows = normalize(pl_old)
    assert len(new_rows) == 6
    assert new_rows == old_rows
    overridden = next(
        r for r in new_rows if r["model_name"] == "unregistered/test-model"
    )
    assert overridden["experiments"] is not None
    experiments = json.loads(overridden["experiments"])
    assert experiments["embed_dim"] == 256
    assert experiments["vector_type"] == "single_vector"


def _scored_model_result(
    model_name: str,
    revision: str | None,
    score: float,
    *,
    mteb_version: str | None = "2.27.0",
) -> ModelResult:
    return ModelResult(
        model_meta=ModelMeta.create_empty({"name": model_name}).model_copy(
            update={"revision": revision}
        ),
        task_results=[
            TaskResult(
                task_name="SciFact",
                dataset_revision="1",
                mteb_version=mteb_version,
                evaluation_time=1.0,
                scores={
                    "test": [
                        {
                            "hf_subset": "default",
                            "languages": ["eng-Latn"],
                            "main_score": score,
                        }
                    ]
                },
            )
        ],
    )


@pytest.mark.core
@pytest.mark.parametrize(
    ("revisions", "expected"),
    [
        (["r2", "r1"], ["r1", "r2"]),
        ([None, "r2"], ["r1", "r2", "r3"]),
    ],
)
def test_select_models_multiple_revisions(
    revisions: list[str | None], expected: list[str]
) -> None:
    name = "mteb/baseline-random-encoder"
    results = BenchmarkResults(
        model_results=[
            _scored_model_result(name, "r1", 0.25),
            _scored_model_result(name, "r2", 0.5),
            _scored_model_result(name, "r3", 0.75),
        ]
    )

    selected = results.select_models([name, name], revisions)
    assert [model.model_revision for model in selected] == expected

    meta = mteb.get_model_meta(name)
    models = [meta.model_copy(update={"revision": rev}) for rev in revisions]
    assert results.select_models(models).model_results == selected.model_results


@pytest.fixture
def results_with_missing_revision() -> BenchmarkResults:
    # The benchmark summary table only includes registered models.
    name = "mteb/baseline-random-encoder"
    experiment = _scored_model_result(name, None, 0.5)
    experiment.model_meta = experiment.model_meta.model_copy(
        update={"experiment_kwargs": {"a": 1}}
    )
    return BenchmarkResults(
        model_results=[
            _scored_model_result(name, None, 0.25),
            experiment,
            _scored_model_result("sentence-transformers/all-MiniLM-L6-v2", "rev", 0.75),
        ]
    )


@pytest.mark.core
def test_join_revisions_keeps_missing_revision(
    results_with_missing_revision: BenchmarkResults,
) -> None:
    joined = results_with_missing_revision.join_revisions()

    assert joined.model_results == results_with_missing_revision.model_results


@pytest.mark.core
def test_join_revisions_ignores_results_with_only_empty_splits() -> None:
    model = "org/model-not-in-registry"
    scored = _scored_model_result(model, "older", 0.0, mteb_version="2.24.0")
    scored.task_results[0].scores["validation"] = []
    empty = _scored_model_result(model, "newer", 0.75)
    empty.task_results[0].scores = {"test": []}

    joined = BenchmarkResults(model_results=[empty, scored]).join_revisions()

    assert joined.model_results == [scored]


@pytest.mark.core
@pytest.mark.parametrize("missing", [None, float("nan")])
def test_join_revisions_prefers_results_with_a_main_score(
    missing: float | None,
) -> None:
    model = "org/model-not-in-registry"
    scored = _scored_model_result(model, "older", 0.0, mteb_version="2.24.0")
    unscored = _scored_model_result(model, "newer", 0.75)
    unscored.task_results[0].scores["test"][0]["main_score"] = missing

    joined = BenchmarkResults(model_results=[unscored, scored]).join_revisions()

    assert joined.model_results == [scored]


@pytest.mark.core
@pytest.mark.parametrize("winning_revision", [None, "winner"])
def test_join_revisions_keeps_winning_row(winning_revision: str | None) -> None:
    model = "org/model-not-in-registry"
    winner = _scored_model_result(model, winning_revision, 0.75)
    # A parseable MTEB version outranks an explicit model revision.
    loser = _scored_model_result(model, "loser", 0.25, mteb_version=None)
    loser.model_meta = mteb.get_model_meta("mteb/baseline-random-encoder").model_copy(
        update={"name": model, "revision": loser.model_revision}
    )
    if winning_revision is None:
        winner.model_meta = loser.model_meta.model_copy(update={"revision": None})
    joined = BenchmarkResults(model_results=[loser, winner]).join_revisions()

    assert len(joined.model_results) == 1
    assert joined[0].task_results == winner.task_results
    assert joined[0].model_revision == winner.model_revision
    assert joined[0].model_meta is winner.model_meta


@pytest.mark.core
@pytest.mark.parametrize("output_format", ["wide", "long"])
def test_to_dataframe_keeps_missing_revision(
    results_with_missing_revision: BenchmarkResults, output_format: str
) -> None:
    df = results_with_missing_revision.to_dataframe(
        include_model_revision=True, format=output_format
    )

    if output_format == "wide":
        name = "mteb/baseline-random-encoder"
        assert df[(name, None, "")].item() == 0.25
        assert df[(name, None, "a_1")].item() == 0.5
        assert df[("sentence-transformers/all-MiniLM-L6-v2", "rev", "")].item() == 0.75
    else:
        assert sorted(df["score"]) == [0.25, 0.5, 0.75]
        assert df["model_revision"].isna().sum() == 2


@pytest.mark.core
def test_get_aggregated_scores_keeps_missing_revision(
    results_with_missing_revision: BenchmarkResults,
) -> None:
    scores = results_with_missing_revision.get_aggregated_scores()

    assert {name: score["Mean(Task)"] for name, score in scores.items()} == {
        "mteb/baseline-random-encoder": 0.25,
        "mteb/baseline-random-encoder (a=1)": 0.5,
        "sentence-transformers/all-MiniLM-L6-v2": 0.75,
    }


@pytest.mark.core
@pytest.mark.skipif(_POLARS_TOO_OLD, reason="requires polars >= 1.40.0")
def test_get_benchmark_result_keeps_missing_revision(
    results_with_missing_revision: BenchmarkResults,
) -> None:
    results = results_with_missing_revision
    results.benchmark = Benchmark(
        name="MockBenchmark", tasks=[mteb.get_task("SciFact")]
    )

    df = results.get_benchmark_result()

    assert sorted(df["Mean (Task)"]) == [0.25, 0.5, 0.75]


@pytest.mark.core
def test_to_dataframe(
    benchmark_results: BenchmarkResults,
) -> None:
    required_columns = [
        "model_name",
        "task_name",
        "task_name",
        "score",
        "subset",
        "split",
    ]
    t1 = benchmark_results.to_dataframe(aggregation_level="subset", format="long")
    assert isinstance(t1, pd.DataFrame)
    assert all(col in t1.columns for col in required_columns), "Columns are missing"
    assert t1.shape[0] > 0, "Results table is empty"

    t2 = benchmark_results.to_dataframe(aggregation_level="split", format="long")
    assert all(
        col in t2.columns
        for col in required_columns
        if col not in ["subset"]  # noqa: PLR6201
    ), "Columns are missing"
    assert "subset" not in t2.columns, "Subset column should not be present"
    assert t1.shape[0] >= t2.shape[0], (
        "Aggregation level 'split' should have more rows than 'subset'"
    )

    t3 = benchmark_results.to_dataframe(aggregation_level="task", format="long")
    assert all(
        col in t3.columns
        for col in required_columns
        if col not in ["subset", "split"]  # noqa: PLR6201
    ), "Columns are missing"
    assert "subset" not in t3.columns, "Subset column should not be present"
    assert "split" not in t3.columns, "Split column should not be present"
    assert t2.shape[0] >= t3.shape[0], (
        "Aggregation level 'task' should have more rows than 'split'"
    )

    # test no model revisions
    benchmark_res = benchmark_results.join_revisions()
    t1 = benchmark_res.to_dataframe(aggregation_level="subset", format="long")
    assert "model_revision" not in t1.columns, (
        "Model revision column should not be present"
    )
    # Test the wide format
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    task = mteb.get_task("BornholmBitextMining")

    # simplify down to one model and one task
    br = benchmark_res.select_models([model_name]).select_tasks([task])

    t4_wide = br.to_dataframe(aggregation_level="task", format="wide")
    t4_long = br.to_dataframe(aggregation_level="task", format="long")
    assert isinstance(t4_wide, pd.DataFrame)

    # check that the scores are the same for a given model
    assert t4_wide[model_name][0] == t4_long["score"][0], (
        "The scores in wide and long format should be the same"
    )


@pytest.mark.core
def test_utility_properties(
    benchmark_results: BenchmarkResults,
) -> None:
    br = benchmark_results
    assert isinstance(br.task_names, list)
    assert isinstance(br.task_names[0], str)
    assert isinstance(br.languages, list)
    assert isinstance(br.languages[0], str)
    assert "eng" in br.languages
    assert isinstance(br.model_names, list)
    assert isinstance(br.model_names[0], str)
    assert isinstance(br.model_revisions, list)
    assert isinstance(br.model_revisions[0], dict)
    assert "model_name" in br.model_revisions[0]
    assert "revision" in br.model_revisions[0]
    assert isinstance(br.task_types, list)
    assert isinstance(br.task_types[0], str)
    assert isinstance(br.domains, list)
    assert isinstance(br.domains[0], str)


@pytest.mark.core
@pytest.mark.skipif(_POLARS_TOO_OLD, reason="requires polars >= 1.40.0")
def test_benchmark_results(cache_path: Path) -> None:
    cache = ResultCache(cache_path)
    bench = Benchmark(
        name="MockBenchmark",
        tasks=mteb.get_tasks(
            [
                "NanoSCIDOCSRetrieval",
                "Banking77Classification",
            ],
        ),
    )
    results = cache.load_results(
        tasks=bench,
        models=[
            "sentence-transformers/all-MiniLM-L6-v2",
            "mteb/baseline-random-encoder",
        ],
    )
    df = results.get_benchmark_result()

    assert "Classification" in df.columns
    assert "Retrieval" in df.columns
    assert df.shape[0] == 2
    assert df.loc[0, "Mean (Task)"] == pytest.approx(0.616616)


@pytest.mark.core
@pytest.mark.skipif(_POLARS_TOO_OLD, reason="requires polars >= 1.40.0")
def test_benchmark_results_model_filters_keep_benchmark(cache_path: Path) -> None:
    cache = ResultCache(cache_path)
    bench = Benchmark(
        name="MockBenchmark",
        tasks=mteb.get_tasks(
            [
                "NanoSCIDOCSRetrieval",
                "Banking77Classification",
            ],
        ),
    )
    results = cache.load_results(tasks=bench)
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    for filtered in [
        results.select_models([model_name]),
        results._filter_models(model_names=[model_name]),
    ]:
        assert filtered.benchmark is bench
        df = filtered.get_benchmark_result()
        assert df.shape[0] == 1
        assert df.loc[0, "Mean (Task)"] == pytest.approx(0.616616)


@pytest.mark.parametrize(
    ("other_version", "expected_revision"),
    [
        ("1.0.0", "resumed"),  # the range is newer
        ("2.25.0", "other"),  # part of the range is older
    ],
)
def test_join_revisions_compares_version_ranges(
    other_version: str, expected_revision: str
) -> None:
    """A run resumed with a newer mteb stores a version range, which has to be compared like a single version."""

    def _model_result(revision: str, version: str) -> ModelResult:
        task_result = TaskResult(
            dataset_revision="1",
            task_name="NFCorpus",
            mteb_version=version,
            scores={
                "test": [
                    {
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                        "main_score": 0.5,
                        "mteb_version": version.rsplit("-", maxsplit=1)[-1],
                    }
                ]
            },
            evaluation_time=1.0,
        )
        return ModelResult(
            model_meta=ModelMeta.create_empty(
                {"name": "org/model-not-in-registry", "revision": revision}
            ),
            task_results=[task_result],
        )

    results = BenchmarkResults(
        model_results=[
            _model_result("other", other_version),
            _model_result("resumed", "2.20.0-2.27.0"),
        ]
    )

    joined = results.join_revisions()

    assert [m.model_revision for m in joined.model_results] == [expected_revision]


@pytest.mark.parametrize("first_revision", [None, "first"])
def test_get_aggregated_scores_without_benchmark_joins_model_parts(
    first_revision: str | None,
) -> None:
    """Parts of a model kept from two revisions are combined, and an experiment stays apart."""

    def _model_result(
        revision: str | None,
        task_name: str,
        score: float,
        experiment_kwargs: dict[str, bool] | None = None,
    ) -> ModelResult:
        task_result = TaskResult(
            dataset_revision="1",
            task_name=task_name,
            mteb_version="2.27.0",
            scores={
                "test": [
                    {
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                        "main_score": score,
                    }
                ]
            },
            evaluation_time=1.0,
        )
        return ModelResult(
            model_meta=ModelMeta.create_empty(
                {"name": "org/model-not-in-registry"}
            ).model_copy(
                update={"revision": revision, "experiment_kwargs": experiment_kwargs}
            ),
            task_results=[task_result],
        )

    results = BenchmarkResults(
        model_results=[
            _model_result(first_revision, "NFCorpus", 0.2),
            _model_result("second", "Banking77Classification", 0.8),
            _model_result(
                "first", "NFCorpus", 0.6, experiment_kwargs={"normalize": False}
            ),
        ]
    )

    scores = results.get_aggregated_scores()

    assert scores == {
        "org/model-not-in-registry": {
            "Mean(Task)": pytest.approx(0.5),
            "Mean(TaskType)": pytest.approx(0.5),
        },
        "org/model-not-in-registry (normalize=False)": {
            "Mean(Task)": pytest.approx(0.6),
            "Mean(TaskType)": pytest.approx(0.6),
        },
    }


@pytest.mark.skipif(_POLARS_TOO_OLD, reason="requires polars >= 1.40.0")
def test_join_revisions_keeps_benchmark(cache_path: Path) -> None:
    cache = ResultCache(cache_path)
    bench = Benchmark(
        name="MockBenchmark",
        tasks=mteb.get_tasks(
            [
                "NanoSCIDOCSRetrieval",
                "Banking77Classification",
            ],
        ),
    )
    results = cache.load_results(tasks=bench)
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    joined = results.select_models([model_name]).join_revisions()
    assert joined.benchmark is bench
    df = joined.get_benchmark_result()
    assert df.shape[0] == 1
    assert df.loc[0, "Mean (Task)"] == pytest.approx(0.616616)

    # the early return for results without any task results keeps it as well
    empty = results.select_models(["no-such-model"]).join_revisions()
    assert empty.benchmark is bench


@pytest.mark.skipif(_POLARS_TOO_OLD, reason="requires polars >= 1.40.0")
def test_regenerate_model_card_keeps_one_unchanged_results_table(
    cache_path: Path, tmp_path: Path
) -> None:
    path = tmp_path / "README.md"
    path.write_text("---\ntags: [mteb]\n---\n# My model\n", encoding="utf-8")
    cache = ResultCache(cache_path)
    tasks = mteb.get_tasks(["Banking77Classification"])
    for name in ("Classification", "Classification", "Other"):
        generate_model_card(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            benchmarks=[Benchmark(name=name, tasks=tasks)],
            results_cache=cache,
            existing_model_card_id_or_path=path,
            output_path=path,
            add_table_to_model_card=True,
        )

    content = path.read_text(encoding="utf-8")
    assert "# My model" in content
    assert "Mean (Task)" in content
    assert content.count("## Benchmark: Classification") == 1
    assert content.count("## Benchmark: Other") == 1


@pytest.mark.skipif(_POLARS_TOO_OLD, reason="requires polars >= 1.40.0")
def test_generate_model_card_with_table_and_benchmarks(
    cache_path: Path, tmp_path: Path
) -> None:
    """Test generating model card with results table for multiple benchmarks and models."""
    test_folder = Path(__file__).parent.parent
    golden_files_path = test_folder / "create_meta"
    output_path = tmp_path / "model_card_benchmark.md"
    golden_file = golden_files_path / "model_card_benchmark_gold.md"

    # Create benchmarks
    benchmarks = [
        Benchmark(
            name="STS_Benchmark",
            tasks=mteb.get_tasks(["STS12", "STS13"]),
        ),
        Benchmark(
            name="Classification_Benchmark",
            tasks=mteb.get_tasks(["Banking77Classification"]),
        ),
    ]

    generate_model_card(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        benchmarks=benchmarks,
        results_cache=ResultCache(cache_path),
        output_path=output_path,
        add_table_to_model_card=True,
        models_to_compare=["mteb/baseline-random-encoder"],
    )

    assert output_path.exists(), "Model card file not created"
    assert output_path.stat().st_size > 0, "Model card file is empty"

    with output_path.open("r", encoding="utf-8") as f:
        output_content = f.read()

    assert golden_file.exists(), f"Golden file not found: {golden_file}"
    with golden_file.open("r", encoding="utf-8") as f:
        golden_content = f.read()

    def extract_table(content: str) -> list[str]:
        """Extract markdown table rows from content."""
        lines = content.split("\n")
        table_rows = []
        in_table = False

        for line in lines:
            if "# MTEB Results" in line or "# MTEB results" in line:
                in_table = True
                continue

            if in_table:
                # Table rows contain pipes
                if "|" in line:
                    # Normalize whitespace in table rows
                    normalized = "|".join(cell.strip() for cell in line.split("|"))
                    table_rows.append(normalized)
                elif not line.strip():
                    # Empty line might signal end of table
                    if table_rows:
                        break

        return table_rows

    output_table = extract_table(output_content)
    golden_table = extract_table(golden_content)

    # Validate table exists
    assert len(output_table) > 0, "Output table not found"
    assert len(golden_table) > 0, "Golden table not found"

    # Compare table structure (header and separator)
    assert len(output_table) >= 2, (
        "Output table should have at least header and separator"
    )
    assert len(golden_table) >= 2, (
        "Golden table should have at least header and separator"
    )

    # Compare headers
    assert output_table[0] == golden_table[0], (
        f"Table headers don't match.\n"
        f"Expected: {golden_table[0]}\n"
        f"Got: {output_table[0]}"
    )

    # Compare data rows (skip header and separator)
    output_data_rows = output_table[2:]
    golden_data_rows = golden_table[2:]

    assert len(output_data_rows) == len(golden_data_rows), (
        f"Number of data rows doesn't match.\n"
        f"Expected {len(golden_data_rows)} rows, got {len(output_data_rows)}"
    )

    # Compare each data row
    for i, (output_row, golden_row) in enumerate(
        zip(output_data_rows, golden_data_rows, strict=True)
    ):
        assert output_row == golden_row, (
            f"Row {i} doesn't match.\nExpected: {golden_row}\nGot: {output_row}"
        )


def test_aggregate_scores_preserve_colliding_experiment_labels(
    benchmark_results: BenchmarkResults,
):
    base = benchmark_results.select_models(
        ["mteb/baseline-random-encoder"]
    ).model_results[0]
    meta = mteb.get_model_meta(base.model_name)
    runs = []
    for kwargs in ({"a": "x, b=y"}, {"a": "x", "b": "y"}):
        experiment = meta.model_copy(update={"experiment_kwargs": kwargs})
        runs.append(
            base.model_copy(
                update={
                    "model_meta": experiment,
                }
            )
        )
    scores = BenchmarkResults(model_results=runs).get_aggregated_scores()
    assert len(scores) == 2
    assert f"{base.model_name} (a=x, b=y)" in scores


@pytest.mark.parametrize("include_model_revision", [False, True])
def test_dataframe_exports_each_experiment(include_model_revision):
    model = "mteb/baseline-random-encoder"
    runs = []
    for experiment, score in [(None, 0.2), ({"a": 1}, 0.8)]:
        result = TaskResult(
            dataset_revision="1",
            task_name="SciFact",
            mteb_version="2.27.0",
            scores={
                "test": [
                    {
                        "hf_subset": "default",
                        "main_score": score,
                        "languages": ["eng-Latn"],
                    }
                ]
            },
            evaluation_time=1.0,
        )
        runs.append(
            ModelResult(
                model_meta=ModelMeta.create_empty(
                    {"name": model, "revision": "rev", "experiment_kwargs": experiment}
                ),
                task_results=[result],
            )
        )
    results = BenchmarkResults(model_results=runs)
    long = results.to_dataframe(
        include_model_revision=include_model_revision, format="long"
    )
    assert dict(zip(long["experiment_id"], long["score"], strict=True)) == {
        "": 0.2,
        "a_1": 0.8,
    }
    wide = results.to_dataframe(include_model_revision=include_model_revision)
    key = (model, "rev") if include_model_revision else (model,)
    assert wide[(*key, "")].item() == 0.2
    assert wide[(*key, "a_1")].item() == 0.8


@pytest.mark.parametrize("include_model_revision", [False, True])
def test_to_dataframe_nulls_partly_evaluated_tasks(
    benchmark_results: BenchmarkResults, include_model_revision: bool
):
    # In the mock cache all-MiniLM-L6-v2 has no test/catalan score for this task.
    partial = "sentence-transformers/all-MiniLM-L6-v2"
    full = "mteb/baseline-random-encoder"
    task = mteb.get_task("CataloniaTweetClassification")
    results = (
        benchmark_results.select_models([partial, full])
        .join_revisions()
        .select_tasks([task])
    )

    def scores(
        level: str, by: tuple[str, ...] = (), aggregation_fn=None
    ) -> dict[tuple[str, ...], float]:
        df = results.to_dataframe(
            aggregation_level=level,
            aggregation_fn=aggregation_fn,
            include_model_revision=include_model_revision,
            format="long",
        )
        rows = df[["model_name", *by, "score"]].itertuples(index=False)
        return {tuple(keys): score for *keys, score in rows}

    task_scores = scores("task")
    assert pd.isna(task_scores[(partial,)])
    assert task_scores[(full,)] == pytest.approx(0.3373515)

    split_scores = scores("split", by=("split",))
    assert pd.isna(split_scores[(partial, "test")])
    assert split_scores[(partial, "validation")] == pytest.approx(0.444954)

    language_scores = scores("language", by=("language",))
    assert pd.isna(language_scores[(partial, "cat-Latn")])
    assert pd.isna(language_scores[(partial, "spa-Latn")])
    assert language_scores[(full, "cat-Latn")] == pytest.approx(0.339179)

    # A custom aggregation still gets every score, missing ones included.
    custom = scores("task", aggregation_fn=lambda task_scores: task_scores.mean())
    assert custom[(partial,)] == pytest.approx(0.451613)


@pytest.mark.parametrize("aggregation_level", ["task", "language"])
def test_to_dataframe_wide_keeps_partly_evaluated_models(
    benchmark_results: BenchmarkResults, aggregation_level: str
):
    partial = "sentence-transformers/all-MiniLM-L6-v2"
    task = mteb.get_task("CataloniaTweetClassification")
    results = (
        benchmark_results.select_models([partial]).join_revisions().select_tasks([task])
    )

    df = results.to_dataframe(aggregation_level=aggregation_level)

    assert len(df) > 0
    assert df[partial].isna().all()


def test_to_disk_with_benchmark(cache_path: Path, tmp_path: Path) -> None:
    """Results loaded for a benchmark hold its tasks, which can't be written to JSON."""
    bench = Benchmark(
        name="MockBenchmark", tasks=mteb.get_tasks(["Banking77Classification"])
    )
    results = ResultCache(cache_path).load_results(tasks=bench)
    assert results.benchmark is bench
    path = tmp_path / "results.json"

    results.to_disk(path)

    loaded = BenchmarkResults.from_disk(path)
    assert loaded.model_names == results.model_names


@pytest.mark.parametrize("cls", [ModelResult, BenchmarkResults])
def test_load_saved_results_with_loader_name(cls, tmp_path):
    """Results read from the cache hold the name of the model loader, not the function."""
    meta = mteb.get_model_meta("mteb/baseline-random-encoder")
    loader_name = meta.loader.__name__
    model_result = ModelResult(
        task_results=[],
        model_meta=ModelMeta.model_construct(**{**dict(meta), "loader": loader_name}),
    )
    results = (
        model_result
        if cls is ModelResult
        else BenchmarkResults(model_results=[model_result])
    )
    path = tmp_path / "results.json"
    results.to_disk(path)

    loaded = cls.from_disk(path)

    loaded_result = loaded if cls is ModelResult else loaded.model_results[0]
    assert loaded_result.model_meta.loader.__name__ == loader_name
