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


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("MTEB(eng, v2)", "v2"),
        ("ViDoRe(v3.1, reranking)", "v3.1 Reranking"),
        ("RTEB(v1)", "v1"),
        ("BEIR", None),
    ],
)
def test_benchmark_version(name, version):
    pytest.importorskip("fastapi")
    from mteb.api.schemas import BenchmarkSchema

    benchmark = mteb.get_benchmark(name)
    assert benchmark.version == version
    schema = BenchmarkSchema.from_benchmark(benchmark)
    assert schema.model_dump(by_alias=True)["version"] == version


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


def test_build_task_scores_excludes_nan_before_ranking():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    task = "Banking77Classification"
    frame = pl.DataFrame(
        {
            "model_name": [
                "intfloat/e5-small-v2",
                FULL_MODEL,
                "sentence-transformers/all-MiniLM-L6-v2",
            ],
            "task_name": [task] * 3,
            "split": ["test"] * 3,
            "subset": ["default"] * 3,
            "score": [0.5, float("nan"), 0.9],
        }
    )

    rows = build_task_scores(task, all_df=frame).rows
    assert [(row.rank, row.score) for row in rows] == [(1, 0.9), (2, 0.5)]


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


def test_build_summary_rows_reads_bt_score():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _build_summary_rows

    task = "Banking77Classification"
    bench = Benchmark(name="bt-test", tasks=mteb.get_tasks([task]))
    summary = bench._create_summary_table(
        pl.DataFrame(
            {
                "model_name": [FULL_MODEL, "mteb/baseline-bm25s"],
                "task_name": [task] * 2,
                "split": ["test"] * 2,
                "subset": ["default"] * 2,
                "score": [0.8, 0.2],
            }
        )
    )

    rows = _build_summary_rows(summary.df, summary, [], {}, {}, {}, False)

    assert [r.bt_score for r in rows] == summary.df["BT Score"].to_list()
    assert rows[0].bt_score > rows[1].bt_score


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


def test_coverage_counts_only_registered_models_with_valid_scores():
    pytest.importorskip("fastapi")
    from mteb.api import routes
    from mteb.get_tasks import _TASKS_REGISTRY

    task = "Banking77Classification"
    benchmark = Benchmark(name="coverage", tasks=mteb.get_tasks([task]))
    frame = pl.DataFrame(
        {
            "model_name": [
                FULL_MODEL,
                "sentence-transformers/all-MiniLM-L6-v2",
                "org/unregistered",
            ],
            "_experiment_id": [""] * 3,
            "task_name": [task] * 3,
            "split": ["test"] * 3,
            "subset": ["default"] * 3,
            "score": [0.5, float("nan"), 0.9],
        }
    )

    assert routes._count_full_models_by_benchmark({"coverage": frame}, [benchmark]) == {
        "coverage": 1
    }
    assert routes._count_full_models_by_task(frame, {task: _TASKS_REGISTRY[task]}) == {
        task: 1
    }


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


def test_per_language_rows_count_repeated_language_once():
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _build_per_language_rows

    # "eng-eng" lists English twice; it must not weigh twice in the English mean.
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 2,
            "task_name": ["MLQARetrieval"] * 2,
            "split": ["test"] * 2,
            "subset": ["eng-eng", "eng-deu"],
            "language": [["eng-Latn", "eng-Latn"], ["eng-Latn", "deu-Latn"]],
            "score": [0.9, 0.3],
        }
    )

    [row] = _build_per_language_rows(frame)

    assert row.scores_by_language == pytest.approx({"English": 0.6, "German": 0.3})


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


def test_build_task_scores_trained_on_counts_adapted_tasks():
    """A model trained on a dataset is also trained on tasks adapted from it."""
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    model = "Qwen/Qwen3-Embedding-8B"
    task = "MIRACLRetrievalHardNegatives"
    training = mteb.get_model_meta(model).training_datasets
    assert "MIRACLRetrieval" in training
    assert task not in training
    unified = pl.DataFrame(
        {
            "model_name": [model, FULL_MODEL],
            "task_name": [task] * 2,
            "split": ["dev"] * 2,
            "subset": ["en"] * 2,
            "score": [0.6, 0.1],
        }
    )

    rows = build_task_scores(task, all_df=unified).rows

    trained = {row.model.name: row.trained_on for row in rows}
    assert trained[model] is True


def test_build_task_scores_trained_on_without_training_data():
    """A model that declares no training data was not trained on the task."""
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import build_task_scores

    task = "MIRACLRetrievalHardNegatives"
    assert mteb.get_model_meta(FULL_MODEL).training_datasets == set()
    unified = pl.DataFrame(
        {
            "model_name": [FULL_MODEL],
            "task_name": [task],
            "split": ["dev"],
            "subset": ["en"],
            "score": [0.1],
        }
    )

    (row,) = build_task_scores(task, all_df=unified).rows

    assert row.trained_on is False


def test_build_summary_rows_omits_absent_group_scores():
    """The summary may declare a group whose score is null for every model."""
    pytest.importorskip("fastapi")
    from mteb.api.aggregators import _build_summary_rows
    from mteb.benchmarks._create_table import _create_summary_table

    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL],
            "task_name": ["Banking77Classification"],
            "split": ["test"],
            "subset": ["default"],
            "score": [0.5],
        }
    )
    grouping = CustomGrouping(
        name="Coverage",
        groups=(
            CustomGroup(
                label="Present", tasks=[mteb.get_task("Banking77Classification")]
            ),
            CustomGroup(
                label="Absent", tasks=[mteb.get_task("CataloniaTweetClassification")]
            ),
        ),
    )
    summary = _create_summary_table(frame, aggregations=(grouping,))
    assert summary.custom_group_cols["Coverage"] == (
        "__cg__Coverage::Present",
        "__cg__Coverage::Absent",
    )
    assert summary.df["__cg__Coverage::Absent"].null_count() == 1
    rows = _build_summary_rows(
        summary.df,
        summary,
        type_cols=[],
        per_task_rows={},
        trained_on_by_model={},
        task_to_type={},
        language_filtered=True,
        custom_group_cols_by_dim=summary.custom_group_cols,
    )
    assert rows[0].scores_by_custom_group == {"Coverage": {"Present": 0.5}}
    assert rows[0].model_dump_json()


@pytest.mark.parametrize("languages", [("Catalan",), ("cat-Latn",)])
def test_language_filter_requires_only_selected_custom_group_cells(
    monkeypatch, languages, mock_mteb_cache
):
    import asyncio

    pytest.importorskip("fastapi")
    from mteb.api import aggregators, frames

    task = mteb.get_task("CataloniaTweetClassification")
    banking = mteb.get_task("Banking77Classification")
    scoped = mteb.get_task(task.metadata.name, eval_splits=["test"])
    bench = Benchmark(
        name="filtered-custom-groups",
        tasks=[task, banking],
        aggregations=(
            CustomGrouping(
                name="Coverage",
                groups=(CustomGroup(label="Whole", tasks=[task, banking]),),
            ),
            CustomGrouping(
                name="Split",
                groups=(CustomGroup(label="Test", tasks=[scoped]),),
            ),
        ),
    )
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 4,
            "task_name": [task.metadata.name] * 3 + [banking.metadata.name],
            "subset": ["catalan", "catalan", "spanish", "default"],
            "split": ["test", "validation", "test", "test"],
            "language": [["cat-Latn"], ["cat-Latn"], ["spa-Latn"], ["eng-Latn"]],
            "score": [0.4, 0.8, 0.2, 0.1],
        }
    )
    monkeypatch.setattr(mteb, "get_benchmark", lambda name: bench)
    monkeypatch.setattr(
        frames, "_load_per_benchmark_frames", lambda: ({bench.name: frame}, frame)
    )

    def scores():
        summary = asyncio.run(
            aggregators.build_benchmark_summary(bench.name, mock_mteb_cache, languages)
        )
        return summary.rows[0].scores_by_custom_group

    assert scores() == {
        "Coverage": {"Whole": pytest.approx(0.6)},
        "Split": {"Test": 0.4},
    }
    frame = frame.filter(pl.col("split") != "validation")
    assert scores() == {"Coverage": {}, "Split": {"Test": 0.4}}
