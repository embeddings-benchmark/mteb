"""Tests for the CustomGroup(ing) plumbing in mteb.api.aggregators/schemas.

Covers the scoped (subset-/split-narrowed) task-entry additions: schema
construction of `tasks`/`tasks_complete`, and `_build_summary_rows` keeping
custom-group scores at their strict (all-or-nothing) value even under a
language filter, unlike `Mean(Task)`/`Mean(TaskType)`.
"""

from __future__ import annotations

import polars as pl
import pytest

import mteb
from mteb.benchmarks._create_table import SummaryTable
from mteb.benchmarks.benchmark import Benchmark, CustomGroup, CustomGrouping

FULL_MODEL = "mteb/baseline-random-encoder"


def _custom_grouping_schema(grouping: CustomGrouping):
    pytest.importorskip("fastapi")
    from mteb.api.schemas import BenchmarkSchema

    bench = Benchmark(
        name="mock_aggregators_schema",
        tasks=mteb.get_tasks(
            ["Banking77Classification", "CataloniaTweetClassification"]
        ),
        aggregations=(grouping,),
    )
    schema = BenchmarkSchema.from_benchmark(bench)
    (out,) = schema.custom_groupings
    return {g.label: g for g in out.groups}


def test_custom_group_schema_whole_task_only_group_is_complete():
    grouping = CustomGrouping(
        name="Dim",
        groups=(
            CustomGroup(
                label="Whole", tasks=mteb.get_tasks(["Banking77Classification"])
            ),
        ),
    )
    groups = _custom_grouping_schema(grouping)
    assert groups["Whole"].tasks == ["Banking77Classification"]
    assert groups["Whole"].tasks_complete is True


def test_custom_group_schema_scoped_only_group_is_incomplete_and_empty_tasks():
    scoped = mteb.get_task("CataloniaTweetClassification", hf_subsets=["catalan"])
    grouping = CustomGrouping(
        name="Dim", groups=(CustomGroup(label="Scoped", tasks=[scoped]),)
    )
    groups = _custom_grouping_schema(grouping)
    assert groups["Scoped"].tasks == []
    assert groups["Scoped"].tasks_complete is False


def test_custom_group_schema_mixed_group_lists_whole_tasks_only_and_is_incomplete():
    scoped = mteb.get_task("CataloniaTweetClassification", hf_subsets=["catalan"])
    whole = mteb.get_task("Banking77Classification")
    grouping = CustomGrouping(
        name="Dim", groups=(CustomGroup(label="Mixed", tasks=[scoped, whole]),)
    )
    groups = _custom_grouping_schema(grouping)
    assert groups["Mixed"].tasks == ["Banking77Classification"]
    assert groups["Mixed"].tasks_complete is False


def _summary_pl(cols: dict[str, list]) -> pl.DataFrame:
    return pl.DataFrame(cols)


def test_build_summary_rows_custom_groups_stay_strict_under_language_filter():
    """Custom-group scores are never recomputed leniently -- every task in a
    group must have a score, unlike Mean(Task)/Mean(TaskType), which average
    over whatever's present after a language filter."""
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _build_summary_rows

    summary_pl = _summary_pl(
        {
            "Model": [FULL_MODEL],
            "Rank (Borda)": [1],
            "Mean (Task)": [0.5],
            "Mean (TaskType)": [0.5],
            "__cg__WholeDim::G1": [0.5],
            "__cg__ScopedDim::G2": [0.9],
        }
    )
    summary = SummaryTable(df=summary_pl)
    custom_group_cols_by_dim = {
        "WholeDim": ("__cg__WholeDim::G1",),
        "ScopedDim": ("__cg__ScopedDim::G2",),
    }
    # Even though the model has a post-filter score for t1 (which feeds
    # WholeDim::G1), that's irrelevant now -- custom groups always keep
    # their strict, polars-computed value.
    per_task_rows = {FULL_MODEL: {"t1": 0.7}}

    rows = _build_summary_rows(
        summary_pl,
        summary,
        type_cols=[],
        per_task_rows=per_task_rows,
        trained_on_by_model={},
        task_to_type={},
        language_filtered=True,
        custom_group_cols_by_dim=custom_group_cols_by_dim,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row.scores_by_custom_group["WholeDim"]["G1"] == 0.5
    assert row.scores_by_custom_group["ScopedDim"]["G2"] == 0.9


def test_build_summary_rows_strict_when_not_language_filtered():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _build_summary_rows

    summary_pl = _summary_pl(
        {
            "Model": [FULL_MODEL],
            "Rank (Borda)": [1],
            "Mean (Task)": [0.5],
            "Mean (TaskType)": [0.5],
            "__cg__WholeDim::G1": [0.5],
        }
    )
    summary = SummaryTable(df=summary_pl)
    custom_group_cols_by_dim = {"WholeDim": ("__cg__WholeDim::G1",)}

    rows = _build_summary_rows(
        summary_pl,
        summary,
        type_cols=[],
        per_task_rows={FULL_MODEL: {"t1": 0.7}},
        trained_on_by_model={},
        task_to_type={},
        language_filtered=False,
        custom_group_cols_by_dim=custom_group_cols_by_dim,
    )

    assert rows[0].scores_by_custom_group["WholeDim"]["G1"] == 0.5


def test_build_task_scores_ignores_splits_outside_eval_splits():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    task = "SprintDuplicateQuestions"
    assert list(mteb.get_task(task).metadata.eval_splits) == ["test"]
    other_model = "sentence-transformers/all-MiniLM-L6-v2"
    unified = pl.DataFrame(
        {
            "model_name": [FULL_MODEL, FULL_MODEL, other_model],
            "task_name": [task] * 3,
            "split": ["test", "validation", "test"],
            "subset": ["default"] * 3,
            "score": [0.6, 0.9, 0.7],
        }
    )

    result = build_task_scores(task, all_df=unified)

    assert result.splits == ["test"]
    scores = {row.model.name: row.score for row in result.rows}
    assert scores == {FULL_MODEL: 0.6, other_model: 0.7}
    assert all(
        "validation" not in s for row in result.rows for s in row.subset_scores.values()
    )


def test_build_task_scores_ignores_subsets_outside_hf_subsets():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    task = "HUMEWikipediaRerankingMultilingual"
    subsets = list(mteb.get_task(task).metadata.hf_subsets)
    assert "eng" not in subsets
    other_model = "sentence-transformers/all-MiniLM-L6-v2"
    unified = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * (len(subsets) + 1)
            + [other_model] * len(subsets),
            "task_name": [task] * (2 * len(subsets) + 1),
            "split": ["test"] * (2 * len(subsets) + 1),
            "subset": [*subsets, "eng", *subsets],
            "score": [0.6] * len(subsets) + [0.9] + [0.7] * len(subsets),
        }
    )
    result = build_task_scores(task, all_df=unified)

    assert result.subsets == sorted(subsets)
    scores = {row.model.name: row.score for row in result.rows}
    assert scores == pytest.approx({FULL_MODEL: 0.6, other_model: 0.7})


def test_build_task_scores_averages_splits():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    task = "CataloniaTweetClassification"
    assert list(mteb.get_task(task).metadata.eval_splits) == ["validation", "test"]
    other_model = "sentence-transformers/all-MiniLM-L6-v2"
    unified = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 4 + [other_model] * 4,
            "task_name": [task] * 8,
            "split": ["validation", "test"] * 4,
            "subset": ["catalan", "catalan", "spanish", "spanish"] * 2,
            "score": [0.9, 0.1, 0.9, 0.1] + [0.6] * 4,
        }
    )

    rows = build_task_scores(task, all_df=unified).rows

    scores = {row.model.name: row.score for row in rows}
    assert scores == pytest.approx({FULL_MODEL: 0.5, other_model: 0.6})
    assert [row.model.name for row in rows] == [other_model, FULL_MODEL]


@pytest.mark.parametrize("stored_id", [None, "named-run"])
def test_variant_kwargs_follow_table_experiment_id(stored_id: str | None):
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _extract_variant_kwargs

    frame = pl.DataFrame(
        {"model_name": [FULL_MODEL], "experiments": [{"normalize": False}]}
    )
    if stored_id:
        frame = frame.with_columns(pl.lit(stored_id).alias("_experiment_id"))
    assert _extract_variant_kwargs(frame) == {
        (FULL_MODEL, stored_id or "normalize_False"): {"normalize": False}
    }


def test_task_detail_keeps_complementary_experiment_scores():
    pytest.importorskip("fastapi")
    from mteb.api import frames
    from mteb.api.aggregators import build_task_scores

    task = "CataloniaTweetClassification"
    raw = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 8,
            "experiments": [None, None, {"normalize": False}, {"normalize": False}] * 2,
            "task_name": [task] * 8,
            "split": ["test"] * 4 + ["validation"] * 4,
            "subset": ["catalan", "spanish"] * 4,
            "score": [0.9, 0.1, 0.1, 0.9] * 2,
        }
    )
    unified = frames._dedupe_unified(raw)
    rows = build_task_scores(task, all_df=unified).rows
    assert [
        (r.experiments, r.score, r.subset_scores["catalan"]["test"]) for r in rows
    ] == [(None, 0.5, 0.9), ({"normalize": False}, 0.5, 0.1)]


def test_task_detail_model_meta_follows_each_run():
    pytest.importorskip("fastapi")
    from mteb.api import frames
    from mteb.api.adapters import model_meta_to_schema
    from mteb.api.aggregators import build_task_scores
    from mteb.models.model_implementations import MODEL_REGISTRY

    task = "CataloniaTweetClassification"
    raw = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 2,
            "experiments": [
                None,
                {"embed_dim": 128, "model_type": ["sparse"]},
            ],
            "task_name": [task] * 2,
            "split": ["test"] * 2,
            "subset": ["catalan"] * 2,
            "score": [0.2, 0.8],
        }
    )
    unified = frames._dedupe_unified(raw)
    rows = {
        r.experiments is not None: r.model
        for r in build_task_scores(task, all_df=unified).rows
    }
    default = model_meta_to_schema(MODEL_REGISTRY[FULL_MODEL])
    assert rows[False].embedding_dim == default.embedding_dim
    assert rows[False].model_type == default.model_type
    assert rows[True].embedding_dim == 128
    assert rows[True].model_type == "sparse"


def test_coverage_requires_one_complete_run():
    pytest.importorskip("fastapi")
    from mteb.api import frames, routes
    from mteb.get_tasks import _TASKS_REGISTRY

    task = "CataloniaTweetClassification"
    other = "Banking77Classification"
    benchmark = Benchmark(name="coverage", tasks=mteb.get_tasks([task, other]))
    raw = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 5,
            "_experiment_id": ["", "", "named", "named", "named"],
            "task_name": [task, task, task, task, other],
            "subset": ["catalan", "catalan", "spanish", "spanish", "default"],
            "split": ["test", "validation", "test", "validation", "test"],
            "score": [0.5] * 5,
        }
    )
    unified = frames._dedupe_unified(raw)
    # In the benchmark frame each run covers a different task.
    partial = raw.filter(
        pl.col("_experiment_id").eq("") | (pl.col("task_name") == other)
    )
    assert routes._count_full_models_by_benchmark(
        {"coverage": partial}, [benchmark]
    ) == {"coverage": 0}
    tasks = {task: _TASKS_REGISTRY[task], other: _TASKS_REGISTRY[other]}
    assert routes._count_full_models_by_task(unified, tasks) == {other: 1}


def test_experiment_kwargs_survive_summary_language_and_model_detail():
    pytest.importorskip("fastapi")
    from mteb.api import aggregators
    from mteb.api.schemas import BenchmarkSummarySchema

    task = "Banking77Classification"
    bench = Benchmark(name="named-run-test", tasks=mteb.get_tasks([task]))
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 2,
            "experiments": [{"normalize": False}, None],
            "task_name": [task] * 2,
            "split": ["test"] * 2,
            "subset": ["default"] * 2,
            "language": [["eng-Latn"]] * 2,
            "score": [0.8, 0.2],
        }
    )
    summary = bench._create_summary_table(frame)
    rows = aggregators._build_summary_rows(
        summary.df,
        summary,
        [],
        {},
        {},
        {},
        False,
        variants_by_model=aggregators._extract_variant_kwargs(frame),
    )
    assert [(r.experiments, r.rank) for r in rows] == [
        ({"normalize": False}, 1),
        (None, 2),
    ]
    languages = aggregators._build_per_language_rows(frame)
    assert sorted(
        (r.scores_by_language["English"], r.experiments) for r in languages
    ) == [(0.2, None), (0.8, {"normalize": False})]
    payload = BenchmarkSummarySchema(
        benchmark_name=bench.name, task_types=[], tasks=[task], tasks_meta=[], rows=rows
    )
    detail = aggregators._model_scores_from_summaries(FULL_MODEL, [(bench, payload)])
    assert [(r.experiments, r.rank, r.mean_task) for r in detail.rows] == [
        ({"normalize": False}, 1, 0.8),
        (None, 2, 0.2),
    ]


def test_per_language_rows_weigh_tasks_equally():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _build_per_language_rows

    task = "CataloniaTweetClassification"
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 3,
            "task_name": [task, task, "Banking77Classification"],
            "split": ["validation", "test", "test"],
            "subset": ["catalan", "catalan", "default"],
            "language": [["eng-Latn"]] * 3,
            "score": [0.9, 0.9, 0.3],
        }
    )

    [row] = _build_per_language_rows(frame)

    assert row.scores_by_language == pytest.approx({"English": 0.6})


@pytest.mark.parametrize(
    ("splits", "expected_count", "expected_score"),
    [
        (["validation", "test"], 1, 0.5),
        # no model has run "validation", which the metadata still requires
        (["test"], 0, None),
    ],
)
def test_coverage_requires_every_split_and_subset(
    splits: list[str], expected_count: int, expected_score: float | None
):
    pytest.importorskip("fastapi")
    from mteb.api import routes
    from mteb.api.aggregators import build_task_scores

    task = "CataloniaTweetClassification"
    benchmark = Benchmark(name="coverage", tasks=mteb.get_tasks([task]))
    cells = [(split, subset) for split in splits for subset in ("catalan", "spanish")]
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * len(cells),
            "_experiment_id": [""] * len(cells),
            "task_name": [task] * len(cells),
            "split": [split for split, _ in cells],
            "subset": [subset for _, subset in cells],
            "score": [0.5] * len(cells),
        }
    )

    assert routes._count_full_models_by_benchmark({"coverage": frame}, [benchmark]) == {
        "coverage": expected_count
    }
    (row,) = build_task_scores(task, all_df=frame).rows
    assert row.score == expected_score


def _summary_for(monkeypatch, bench, scores_by_model, languages=()):
    """Build ``bench``'s API summary; ``scores_by_model`` maps a model to ``(task, subset) -> score``."""
    import asyncio

    from mteb.api import aggregators, frames
    from mteb.results import BenchmarkResults, ModelResult, TaskResult

    def result(task, score):
        return TaskResult(
            dataset_revision="1",
            task_name=task.metadata.name,
            mteb_version="2.0.0",
            evaluation_time=1.0,
            scores={
                split: [
                    {
                        "hf_subset": subset,
                        "main_score": score(task, subset),
                        "languages": task.metadata.hf_subsets_to_langscripts[subset],
                    }
                    for subset in task.hf_subsets
                ]
                for split in task.eval_splits
            },
        )

    results = BenchmarkResults(
        model_results=[
            ModelResult(
                model_name=model,
                model_revision="1",
                task_results=[result(task, score) for task in bench.tasks],
            )
            for model, score in scores_by_model.items()
        ]
    )
    long_df = results._to_results_df(bench.tasks)
    monkeypatch.setattr(
        frames, "_load_per_benchmark_frames", lambda: ({bench.name: long_df}, long_df)
    )
    aggregators._benchmark_language_codes.cache_clear()
    aggregators._trained_on_map_cached.cache_clear()
    try:
        return asyncio.run(
            aggregators.build_benchmark_summary(bench.name, None, languages)
        )
    finally:
        aggregators._benchmark_language_codes.cache_clear()
        aggregators._trained_on_map_cached.cache_clear()


def test_rteb_ranked_tasks_leave_out_private_tasks(monkeypatch):
    pytest.importorskip("fastapi")
    bench = mteb.get_benchmark("RTEB(fin, beta)")
    public = {t.metadata.name for t in bench.tasks if t.metadata.is_public}

    def score(task, _subset):
        return 0.8 if task.metadata.is_public else 0.1

    summary = _summary_for(monkeypatch, bench, {FULL_MODEL: score})
    assert set(summary.ranked_tasks) == public
    assert set(summary.tasks) > public
    assert summary.primary_metric == "mean_task"
    assert summary.sort_by == []
    assert summary.rows[0].mean_task == pytest.approx(0.8)

    # The language filter's means use the same tasks.
    codes = tuple(
        sorted(
            {
                code
                for task in bench.tasks
                for langs in task.metadata.hf_subsets_to_langscripts.values()
                for code in langs
            }
        )
    )
    filtered = _summary_for(monkeypatch, bench, {FULL_MODEL: score}, codes)
    assert filtered.rows[0].mean_task == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("name", "primary_metric", "sort_by"),
    [
        ("ViDoRe(v3)", "mean_task", ["mean_task", "mean_public", "mean_private"]),
        ("MIEB(lite)", "mean_task_type", ["mean_task_type"]),
    ],
)
def test_summary_describes_how_rows_are_ranked(
    monkeypatch, name, primary_metric, sort_by
):
    pytest.importorskip("fastapi")
    bench = mteb.get_benchmark(name)
    summary = _summary_for(monkeypatch, bench, {FULL_MODEL: lambda *_: 0.5})
    assert summary.primary_metric == primary_metric
    assert summary.sort_by == sort_by
    assert summary.subsets_by_task is None
    assert summary.rows[0].scores_by_subset is None


def test_hume_summary_has_the_subset_scores_behind_its_mean(monkeypatch):
    pytest.importorskip("fastapi")
    bench = mteb.get_benchmark("HUME(v1)")

    def score(task, subset):
        return (task.hf_subsets.index(subset) + 1) / 10

    summary = _summary_for(monkeypatch, bench, {FULL_MODEL: score})
    (row,) = summary.rows
    assert summary.primary_metric == "mean_subset"
    cells = [
        row.scores_by_subset[task][subset]
        for task, subsets in summary.subsets_by_task.items()
        for subset in subsets
    ]
    assert len(cells) == sum(len(t.hf_subsets) for t in bench.tasks)
    assert row.mean_task == pytest.approx(sum(cells) / len(cells))


def test_trained_on_tasks_include_tasks_without_results(monkeypatch):
    pytest.importorskip("fastapi")
    from mteb.api import aggregators, frames

    bench = mteb.get_benchmark("NanoBEIR")
    monkeypatch.setattr(
        aggregators,
        "_training_datasets_cached",
        lambda _: frozenset({"NanoNQRetrieval", "NotInTheBenchmark"}),
    )
    long_df = pl.DataFrame(
        {"model_name": [FULL_MODEL], "task_name": ["NanoSciFactRetrieval"]}
    )
    monkeypatch.setattr(
        frames, "_load_per_benchmark_frames", lambda: ({bench.name: long_df}, long_df)
    )
    aggregators._trained_on_map_cached.cache_clear()
    try:
        trained_on = aggregators._trained_on_map_cached(bench.name)
    finally:
        aggregators._trained_on_map_cached.cache_clear()
    assert trained_on == {FULL_MODEL: ("NanoNQRetrieval",)}


def test_task_scores_list_required_subsets_without_results():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL],
            "task_name": ["CataloniaTweetClassification"],
            "split": ["test"],
            "subset": ["spanish"],
            "score": [0.5],
        }
    )
    out = build_task_scores("CataloniaTweetClassification", frame)
    assert out.subsets == ["spanish"]
    assert out.required_subsets == ["catalan", "spanish"]
    assert out.required_splits == ["test", "validation"]
    assert out.rows[0].score is None


def test_per_language_scores_follow_task_and_language_filters(monkeypatch):
    pytest.importorskip("fastapi")
    import asyncio

    from mteb.api import aggregators, frames

    long_df = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 3,
            "task_name": ["A", "B", "B"],
            "split": ["test"] * 3,
            "subset": ["en", "en", "fr"],
            "language": [["eng-Latn"], ["eng-Latn"], ["fra-Latn"]],
            "score": [0.2, 0.6, 0.4],
        }
    )
    name = "NanoBEIR"
    monkeypatch.setattr(
        frames, "_load_per_benchmark_frames", lambda: ({name: long_df}, long_df)
    )

    def scores(tasks=(), languages=()):
        aggregators._benchmark_language_codes.cache_clear()
        out = asyncio.run(
            aggregators.build_benchmark_per_language(name, tasks, languages)
        )
        return [row.scores_by_language for row in out.rows]

    try:
        assert scores() == [pytest.approx({"English": 0.4, "French": 0.4})]
        assert scores(tasks=("B",)) == [pytest.approx({"English": 0.6, "French": 0.4})]
        assert scores(languages=("French",)) == [pytest.approx({"French": 0.4})]
        assert scores(languages=("Klingon",)) == []
    finally:
        aggregators._benchmark_language_codes.cache_clear()
