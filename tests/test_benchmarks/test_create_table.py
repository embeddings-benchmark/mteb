"""Unit tests for the polars-based leaderboard table builders.

Covers issue #5101: a model that only ran a subset of a task's splits must
not have those partial results averaged into its task score as if it were
fully evaluated — the score should come back `None` instead, matching
`build_task_scores`'s existing `fully_covered` check in
`mteb/api/aggregators.py`.
"""

from __future__ import annotations

import polars as pl
import pytest

import mteb
from mteb import ResultCache
from mteb.benchmarks._create_table import (
    _EXPERIMENT_ID_COL,
    _borda_rank_from_long,
    _bt_score_frame,
    _build_per_scope_pivot,
    _build_per_task_pivot,
    _create_per_language_table_from_benchmark_results,
    _create_per_task_table_from_benchmark_results,
    _create_summary_table,
    _get_borda_rank,
    _get_embedding_size,
    _incomplete_subset_pairs,
    _incomplete_task_pairs,
    _pad_missing_scores,
    _split_on_capital,
)
from mteb.benchmarks.benchmark import BenchmarkAggregation, CustomGroup, CustomGrouping
from tests.conftest import _skip_if_datasets_too_old

pytestmark = pytest.mark.core

FULL_MODEL = "mteb/baseline-random-encoder"
PARTIAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

POEM = "PoemSentimentClassification.v2"
BANKING77 = "Banking77Classification"
CATALONIA = "CataloniaTweetClassification"
BORNHOLM = "BornholmBitextMining"


def _task_frame(mock_mteb_cache: ResultCache, task_names: list[str]) -> pl.DataFrame:
    """Long results frame for `task_names`, straight from the mock cache."""
    tasks = mteb.get_tasks(task_names)
    mock_results = mock_mteb_cache.load_results()
    return mock_results.select_tasks(tasks)._to_results_df(tasks)


@_skip_if_datasets_too_old
def test_incomplete_task_pairs_flags_partial_split_coverage(
    mock_mteb_cache: ResultCache,
):
    pl_df = _task_frame(mock_mteb_cache, [POEM])
    pairs = _incomplete_task_pairs(pl_df).sort("model_name", "task_name")
    assert pairs.to_dicts() == [
        {"model_name": PARTIAL_MODEL, _EXPERIMENT_ID_COL: "", "task_name": POEM}
    ]


@_skip_if_datasets_too_old
def test_build_per_task_pivot_nulls_partial_split_coverage(
    mock_mteb_cache: ResultCache,
):
    pl_df = _task_frame(mock_mteb_cache, [POEM, BANKING77])
    pivot = _build_per_task_pivot(pl_df)
    assert pivot is not None
    per_task, task_cols = pivot
    assert {POEM, BANKING77}.issubset(task_cols)

    by_model = {r["model_name"]: r for r in per_task.to_dicts()}
    # Fully-evaluated model keeps its (mean-of-2-splits) score.
    assert by_model[FULL_MODEL][POEM] == pytest.approx(0.251923)
    # Partial-coverage model's Poem cell is null — its real "validation"-only
    # score (0.440385) must not silently outrank the fully-evaluated peer.
    assert by_model[PARTIAL_MODEL][POEM] is None
    # Its single-split Banking77 score is untouched (1 of 1 splits = complete).
    assert by_model[PARTIAL_MODEL][BANKING77] == pytest.approx(0.800422)


@_skip_if_datasets_too_old
@pytest.mark.parametrize(
    "aggregation", [BenchmarkAggregation.MEAN_TASK, BenchmarkAggregation.MEAN_SUBSET]
)
def test_summary_ignores_unregistered_models(aggregation: BenchmarkAggregation):
    unregistered = "org/unregistered"
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL, PARTIAL_MODEL, unregistered] * 2
            + [unregistered],
            "task_name": [BANKING77] * 3 + [CATALONIA] * 3 + [POEM],
            "split": ["test"] * 7,
            "subset": ["default"] * 7,
            "score": [0.9, 0.1, 0.5, 0.1, 0.9, 1.0, 0.7],
        }
    )

    summary = _create_summary_table(frame, aggregations=(aggregation,))

    # Each listed model wins one task, so they should tie for first.
    assert summary.df["Rank (Borda)"].to_list() == [1, 1]
    # A task only the unregistered model ran must not null the listed models' means.
    assert summary.df[summary.primary_metric_col].null_count() == 0


@_skip_if_datasets_too_old
def test_summary_keeps_order_of_task_types():
    task_names = [BANKING77, BORNHOLM, "STS12", "SciFact", "SciDocsRR", "SummEval"]
    frame = pl.DataFrame(
        {
            "model_name": FULL_MODEL,
            "task_name": task_names,
            "split": "test",
            "subset": "default",
            "score": 0.5,
        }
    )
    types = [mteb.get_task(name).metadata.type for name in task_names]
    columns = _create_summary_table(frame).df.columns
    assert [c for c in columns if c in types] == types


@_skip_if_datasets_too_old
def test_create_summary_table_nulls_mean_task_on_partial_split_coverage(
    mock_mteb_cache: ResultCache,
):
    pl_df = _task_frame(mock_mteb_cache, [POEM, BANKING77])
    summary = _create_summary_table(pl_df)
    assert not summary.is_empty
    rows = {r["Model"]: r for r in summary.df.to_dicts()}

    # `_create_summary_table` only surfaces task-*type*-level columns (both
    # Poem and Banking77 are Classification), plus the overall means — not
    # raw per-task columns (those live in the separate per-task table /
    # `PerTaskTab`).
    full_mean = (0.251923 + 0.012532) / 2
    assert rows[FULL_MODEL]["Classification"] == pytest.approx(full_mean)
    assert rows[FULL_MODEL]["Mean (Task)"] == pytest.approx(full_mean)
    assert rows[FULL_MODEL]["Mean (TaskType)"] == pytest.approx(full_mean)

    # Partial coverage nulls Poem's cell in the underlying per-task pivot,
    # which (skipna=False semantics) cascades into the Classification type
    # column and Mean (Task) / Mean (TaskType) — a model can't outrank
    # fully-evaluated peers on the strength of an incomplete split set.
    assert rows[PARTIAL_MODEL]["Classification"] is None
    assert rows[PARTIAL_MODEL]["Mean (Task)"] is None
    assert rows[PARTIAL_MODEL]["Mean (TaskType)"] is None


@_skip_if_datasets_too_old
@pytest.mark.parametrize(
    "aggregation", [BenchmarkAggregation.MEAN_TASK, BenchmarkAggregation.MEAN_SUBSET]
)
def test_hidden_experiment_does_not_take_borda_rank(
    aggregation: BenchmarkAggregation,
):
    pl_df = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 6,
            _EXPERIMENT_ID_COL: [""] * 4 + ["normalize_False"] * 2,
            "task_name": [CATALONIA] * 6,
            "split": ["validation", "test"] * 3,
            "subset": [
                "catalan",
                "catalan",
                "spanish",
                "spanish",
                "catalan",
                "catalan",
            ],
            "score": [0.2] * 4 + [0.8] * 2,
        }
    )

    summary = _create_summary_table(pl_df, aggregations=(aggregation,)).df
    per_task = _create_per_task_table_from_benchmark_results(pl_df)

    assert summary.select(_EXPERIMENT_ID_COL, "Rank (Borda)").rows() == [("", 1)]
    assert per_task.select(_EXPERIMENT_ID_COL, CATALONIA).rows() == [("", 0.2)]


def test_per_task_table_sorts_using_complete_scores():
    experiment = "normalize_False"
    pl_df = pl.DataFrame(
        [
            (FULL_MODEL, "", BANKING77, "test", "default", 0.4),
            (FULL_MODEL, "", POEM, "validation", "default", 0.8),
            (FULL_MODEL, "", CATALONIA, "validation", "catalan", 0.8),
            (FULL_MODEL, experiment, BANKING77, "test", "default", 0.5),
            (FULL_MODEL, experiment, POEM, "validation", "default", 0.2),
            (FULL_MODEL, experiment, POEM, "test", "default", 0.2),
            (FULL_MODEL, experiment, CATALONIA, "validation", "catalan", 0.2),
            (FULL_MODEL, experiment, CATALONIA, "test", "catalan", 0.2),
        ],
        schema=[
            "model_name",
            _EXPERIMENT_ID_COL,
            "task_name",
            "split",
            "subset",
            "score",
        ],
        orient="row",
    )

    per_task = _create_per_task_table_from_benchmark_results(pl_df)

    assert per_task.select(_EXPERIMENT_ID_COL, BANKING77, POEM, CATALONIA).rows() == [
        (experiment, 0.5, 0.2, 0.2),
        ("", 0.4, None, None),
    ]


@pytest.mark.parametrize(
    ("task_type", "expected"),
    [
        ("BitextMining", "Bitext Mining"),
        ("STS", "STS"),
        ("Any2AnyRetrieval", "Any2Any Retrieval"),
        ("Any2AnyMultilingualRetrieval", "Any2Any Multilingual Retrieval"),
        ("VisualSTS(eng)", "Visual STS (eng)"),
    ],
)
def test_split_on_capital_keeps_digits_and_brackets(task_type: str, expected: str):
    assert _split_on_capital(task_type) == expected


def test_borda_rank_ties_models_with_the_same_mean():
    # Equal split means can differ by one float step depending on summation order.
    per_task = pl.DataFrame(
        {
            "model_name": ["a", "b", "c"],
            _EXPERIMENT_ID_COL: ["", "", ""],
            "score": [0.455, 0.45499999999999996, 0.4549999],
        }
    )

    long_rank = _borda_rank_from_long(per_task.with_columns(task_name=pl.lit("task")))
    wide_rank = per_task.select(_get_borda_rank(["score"]))
    bt = _bt_score_frame(per_task, ["score"])

    assert long_rank.sort("model_name")["Rank (Borda)"].to_list() == [1, 1, 3]
    assert wide_rank.to_series().to_list() == [1, 1, 3]
    a, b, c = bt["BT Score"]
    assert a == b > c


@_skip_if_datasets_too_old
def test_incomplete_subset_pairs_flags_partial_split_coverage_per_subset(
    mock_mteb_cache: ResultCache,
):
    pl_df = _task_frame(mock_mteb_cache, [CATALONIA])
    pairs = _incomplete_subset_pairs(pl_df).sort("model_name", "task_name", "subset")
    assert pairs.to_dicts() == [
        {
            "model_name": PARTIAL_MODEL,
            _EXPERIMENT_ID_COL: "",
            "task_name": CATALONIA,
            "subset": "catalan",
        }
    ]


@_skip_if_datasets_too_old
def test_create_summary_table_nulls_mean_on_partial_split_coverage(
    mock_mteb_cache: ResultCache,
):
    pl_df = _task_frame(mock_mteb_cache, [CATALONIA, BANKING77])
    summary = _create_summary_table(
        pl_df,
        aggregations=(
            BenchmarkAggregation.MEAN_TASK,
            BenchmarkAggregation.MEAN_TASK_TYPE,
            BenchmarkAggregation.TASK_TYPES,
            BenchmarkAggregation.MEAN_SUBSET,
        ),
    )
    assert not summary.is_empty
    rows = {r["Model"]: r for r in summary.df.to_dicts()}

    # "full": spanish -> mean(0.333102, 0.337946), catalan -> mean(0.338905,
    # 0.339453), Banking77's one subset = 0.012532; Mean (Subset) is the
    # unweighted mean across all three (task, subset) pairs.
    full_spanish = (0.333102 + 0.337946) / 2
    full_catalan = (0.338905 + 0.339453) / 2
    assert rows[FULL_MODEL]["Mean (Subset)"] == pytest.approx(
        (full_spanish + full_catalan + 0.012532) / 3
    )

    catalonia_task_mean = (0.333102 + 0.337946 + 0.338905 + 0.339453) / 4
    full_task_mean = (catalonia_task_mean + 0.012532) / 2
    assert rows[FULL_MODEL]["Classification"] == pytest.approx(full_task_mean)
    assert rows[FULL_MODEL]["Mean (Task)"] == pytest.approx(full_task_mean)
    assert rows[FULL_MODEL]["Mean (TaskType)"] == pytest.approx(full_task_mean)

    assert rows[PARTIAL_MODEL]["Mean (Subset)"] is None
    assert rows[PARTIAL_MODEL]["Classification"] is None
    assert rows[PARTIAL_MODEL]["Mean (Task)"] is None
    assert rows[PARTIAL_MODEL]["Mean (TaskType)"] is None


@_skip_if_datasets_too_old
def test_create_summary_table_nulls_mean_subset_on_missing_task(
    mock_mteb_cache: ResultCache,
):
    pl_df = _task_frame(mock_mteb_cache, [BORNHOLM, BANKING77])
    summary = _create_summary_table(
        pl_df,
        aggregations=(
            BenchmarkAggregation.MEAN_SUBSET,
            BenchmarkAggregation.TASK_TYPES,
        ),
    )
    rows = {r["Model"]: r for r in summary.df.to_dicts()}

    # Only PARTIAL_MODEL has a Bornholm result, so FULL_MODEL has no score for
    # that (task, subset) pair and its Mean (Subset) must not be its Banking77
    # score alone.
    assert rows[PARTIAL_MODEL]["Mean (Subset)"] == pytest.approx(
        (0.296813 + 0.800422) / 2
    )
    assert rows[FULL_MODEL]["Mean (Subset)"] is None


@_skip_if_datasets_too_old
def test_build_per_scope_pivot_nulls_partial_coverage(mock_mteb_cache: ResultCache):
    """`_build_per_scope_pivot` doesn't apply `_null_incomplete_scores`
    (deliberately, see its docstring): a genuinely missing cell is absent
    from the pivot / null, but a present cell for an otherwise-partial model
    is NOT nulled the way `_build_per_task_pivot` would null it."""
    pl_df = _task_frame(mock_mteb_cache, [CATALONIA, BANKING77])
    pivot = _build_per_scope_pivot(pl_df)
    assert pivot is not None

    catalan_val_col = f"{CATALONIA}::catalan::validation"
    catalan_test_col = f"{CATALONIA}::catalan::test"
    spanish_val_col = f"{CATALONIA}::spanish::validation"
    banking_col = f"{BANKING77}::default::test"
    assert {catalan_val_col, catalan_test_col, spanish_val_col, banking_col}.issubset(
        pivot.cols
    )

    by_model = {r["model_name"]: r for r in pivot.wide.to_dicts()}
    # PARTIAL_MODEL is missing catalan/test entirely -- absent, not nulled by
    # a "rest of the task is incomplete" policy that doesn't apply here.
    assert by_model[PARTIAL_MODEL][catalan_test_col] is None
    # But its catalan/validation cell, which it *did* run, keeps its real
    # (raw, unaveraged-with-anything-else) value -- unlike
    # `_build_per_task_pivot`'s per_task[CATALONIA], which nulls the whole
    # task for this model (see the subset-pairs test above).
    partial_catalan_val_raw = pl_df.filter(
        (pl.col("model_name") == PARTIAL_MODEL)
        & (pl.col("task_name") == CATALONIA)
        & (pl.col("subset") == "catalan")
        & (pl.col("split") == "validation")
    )["score"].mean()
    assert by_model[PARTIAL_MODEL][catalan_val_col] == pytest.approx(
        partial_catalan_val_raw
    )
    assert by_model[FULL_MODEL][catalan_test_col] == pytest.approx(0.339453)


@_skip_if_datasets_too_old
def test_create_summary_table_custom_groups_scoped_hand_computed(
    mock_mteb_cache: ResultCache,
):
    """A scoped + mixed `CustomGrouping` over the Catalonia/Banking77
    partial-coverage fixture: hand-computed values for FULL_MODEL, per-group
    (not dimension-global) nulling for PARTIAL_MODEL."""
    catalan = mteb.get_task(CATALONIA, hf_subsets=["catalan"])
    spanish = mteb.get_task(CATALONIA, hf_subsets=["spanish"])
    banking = mteb.get_task(BANKING77)
    grouping = CustomGrouping(
        name="Language",
        groups=(
            CustomGroup(label="Catalan", tasks=[catalan]),
            CustomGroup(label="Mixed", tasks=[spanish, banking]),
        ),
    )

    pl_df = _task_frame(mock_mteb_cache, [CATALONIA, BANKING77])
    summary = _create_summary_table(
        pl_df, aggregations=(BenchmarkAggregation.MEAN_TASK, grouping)
    )
    assert not summary.is_empty
    assert summary.custom_group_cols["Language"] == (
        "__cg__Language::Catalan",
        "__cg__Language::Mixed",
    )
    rows = {r["Model"]: r for r in summary.df.to_dicts()}

    full_catalan = (0.338905 + 0.339453) / 2
    full_spanish = (0.333102 + 0.337946) / 2
    assert rows[FULL_MODEL]["__cg__Language::Catalan"] == pytest.approx(full_catalan)
    assert rows[FULL_MODEL]["__cg__Language::Mixed"] == pytest.approx(
        (full_spanish + 0.012532) / 2
    )

    # PARTIAL_MODEL is missing catalan/test -> Catalan's only entry is null.
    assert rows[PARTIAL_MODEL]["__cg__Language::Catalan"] is None
    # Mixed's entries (spanish, banking77) are both fully covered by
    # PARTIAL_MODEL -- unaffected by Catalan's gap (per-group, not
    # dimension-global, in the polars path).
    assert rows[PARTIAL_MODEL]["__cg__Language::Mixed"] is not None


@_skip_if_datasets_too_old
def test_scoped_summary_ranks_experiments_and_ignores_nan():
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 3,
            _EXPERIMENT_ID_COL: ["", "better", "missing"],
            "task_name": [CATALONIA] * 3,
            "split": ["test"] * 3,
            "subset": ["catalan"] * 3,
            "score": [0.2, 0.8, float("nan")],
        }
    )
    grouping = CustomGrouping(
        name="Language",
        groups=(
            CustomGroup(
                label="Catalan",
                tasks=[
                    mteb.get_task(
                        CATALONIA, hf_subsets=["catalan"], eval_splits=["test"]
                    )
                ],
            ),
        ),
    )
    summary = _create_summary_table(
        frame, aggregations=(BenchmarkAggregation.MEAN_SUBSET, grouping)
    )
    assert summary.df.sort("Rank (Borda)").select(
        _EXPERIMENT_ID_COL, "__cg__Language::Catalan", "Rank (Borda)"
    ).rows() == [("better", 0.8, 1), ("", 0.2, 2)]


@_skip_if_datasets_too_old
def test_summary_embedding_dimensions_follow_each_run():
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 2,
            "experiments": [None, {"truncate_dim": 128, "embed_dim": 128}],
            "task_name": [BANKING77] * 2,
            "split": ["test"] * 2,
            "subset": ["default"] * 2,
            "score": [0.2, 0.8],
        }
    )
    default_dim = _get_embedding_size(mteb.get_model_meta(FULL_MODEL).embed_dim)
    summary = _create_summary_table(frame)
    assert summary.df.sort("Rank (Borda)").select("Embedding Dimensions").rows() == [
        (128,),
        (default_dim,),
    ]


@pytest.mark.parametrize(
    ("language_view", "expected"),
    [
        (["en"], [("", 0.9), ("multivec", 0.1)]),
        ("all", [("multivec", 0.1, 0.8, 0.8), ("", 0.9, 0.2, 0.2)]),
    ],
)
def test_per_language_table_separates_and_sorts_experiments(language_view, expected):
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 4,
            _EXPERIMENT_ID_COL: ["", "", "multivec", "multivec"],
            "task_name": [BANKING77, BORNHOLM] * 2,
            "split": ["test"] * 4,
            "subset": ["default"] * 4,
            "language": [["en"], ["fr", "de"], ["en"], ["fr", "de"]],
            "score": [0.9, 0.2, 0.1, 0.8],
        }
    )
    table = _create_per_language_table_from_benchmark_results(frame, language_view)
    languages = ["en", "fr", "de"] if language_view == "all" else language_view
    assert table.select(_EXPERIMENT_ID_COL, *languages).rows() == expected
    assert table["Model"].to_list() == [FULL_MODEL, FULL_MODEL]


def test_per_language_table_weighs_tasks_equally():
    # One task has three cells in the language, the other has one.
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 4,
            "task_name": ["many_cells"] * 3 + ["one_cell"],
            "split": ["train", "validation", "test", "test"],
            "subset": ["default"] * 4,
            "language": [["en"]] * 4,
            "score": [0.9, 0.9, 0.9, 0.1],
        }
    )
    table = _create_per_language_table_from_benchmark_results(frame, "all")
    assert table["en"].to_list() == pytest.approx([0.5])


def test_per_language_table_counts_repeated_language_once():
    # "eng-eng" lists English twice; it must not weigh twice in the English mean.
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL] * 2,
            "task_name": ["task"] * 2,
            "split": ["test"] * 2,
            "subset": ["eng-eng", "eng-deu"],
            "language": [["eng", "eng"], ["eng", "deu"]],
            "score": [0.9, 0.3],
        }
    )
    table = _create_per_language_table_from_benchmark_results(frame, "all")
    assert table["eng"].to_list() == pytest.approx([0.6])


@_skip_if_datasets_too_old
def test_per_language_table_leaves_out_partly_evaluated_tasks(
    mock_mteb_cache: ResultCache,
):
    # PARTIAL_MODEL has no test/catalan score for CATALONIA.
    pl_df = _task_frame(mock_mteb_cache, [CATALONIA, BANKING77])
    table = _create_per_language_table_from_benchmark_results(pl_df, "all")
    rows = {r["Model"]: r for r in table.to_dicts()}

    assert rows[PARTIAL_MODEL]["cat-Latn"] is None
    assert rows[PARTIAL_MODEL]["spa-Latn"] is None
    assert rows[PARTIAL_MODEL]["eng-Latn"] == pytest.approx(0.800422)
    assert rows[FULL_MODEL]["cat-Latn"] == pytest.approx(0.339179)


@_skip_if_datasets_too_old
def test_summary_uses_selected_split_subset_pairs(mock_mteb_cache: ResultCache):
    spanish = mteb.get_task(CATALONIA, eval_splits=["test"], hf_subsets=["spanish"])
    catalan = mteb.get_task(
        CATALONIA, eval_splits=["validation"], hf_subsets=["catalan"]
    )
    benchmark = mteb.Benchmark(
        name="repeated_task",
        tasks=[spanish, catalan],
        language_view="all",
        aggregations=(BenchmarkAggregation.MEAN_TASK, BenchmarkAggregation.MEAN_SUBSET),
    )
    results = mock_mteb_cache.load_results(models=[FULL_MODEL])
    frame = results._to_results_df(benchmark.tasks)

    summary = benchmark._create_summary_table(frame)
    assert not summary.is_empty
    expected = (0.337946 + 0.338905) / 2
    assert summary.df["Mean (Task)"].item() == pytest.approx(expected)
    assert summary.df["Mean (Subset)"].item() == pytest.approx(expected)

    partial = frame.filter(pl.col("subset") == "spanish")
    assert benchmark._create_summary_table(partial).is_empty
    selected = {(CATALONIA, "spanish", "test")}
    filtered = benchmark._create_summary_table(partial, selected_cells=selected)
    assert filtered.df["Mean (Task)"].item() == pytest.approx(0.337946)

    missing = mteb.Benchmark(
        name="missing_task",
        tasks=[spanish, catalan, mteb.get_task("STS13")],
        aggregations=benchmark.aggregations,
    )
    summary = missing._create_summary_table(frame).df
    assert summary["Mean (Task)"].item() is None
    assert summary["Mean (Subset)"].item() is None

    assert benchmark._create_per_task_table(frame)[CATALONIA].item() == pytest.approx(
        expected
    )
    languages = benchmark._create_per_language_table(frame)
    assert languages["spa-Latn"].item() == pytest.approx(0.337946)
    assert languages["cat-Latn"].item() == pytest.approx(0.338905)


@pytest.mark.parametrize("placeholders", [True, False])
def test_partial_coverage_does_not_depend_on_visible_models(placeholders: bool):
    cells = [(split, subset) for split in ("validation", "test") for subset in "ab"]
    rows = [
        (model, CATALONIA, split, subset, ["cat-Latn"], score)
        for model, score in ((FULL_MODEL, 0.6), (PARTIAL_MODEL, 0.4))
        for split, subset in cells
        if model == FULL_MODEL or split == "test"
    ]
    if placeholders:
        rows += [
            (PARTIAL_MODEL, CATALONIA, "validation", subset, ["cat-Latn"], None)
            for subset in "ab"
        ]
    pl_df = pl.DataFrame(
        rows,
        schema=["model_name", "task_name", "split", "subset", "language", "score"],
        orient="row",
    )
    if not placeholders:
        pl_df = _pad_missing_scores(pl_df)

    assert pl_df.height == 8
    partial_only = pl_df.filter(pl.col("model_name") == PARTIAL_MODEL)
    for incomplete in (_incomplete_task_pairs, _incomplete_subset_pairs):
        assert set(incomplete(partial_only)["model_name"]) == {PARTIAL_MODEL}
        assert incomplete(pl_df.filter(pl.col("model_name") == FULL_MODEL)).is_empty()
    assert _build_per_task_pivot(partial_only) is None


@_skip_if_datasets_too_old
@pytest.mark.parametrize(
    "aggregation", [BenchmarkAggregation.MEAN_TASK, BenchmarkAggregation.MEAN_SUBSET]
)
def test_scoped_group_missing_split_after_model_filter(aggregation):
    catalan = mteb.get_task(CATALONIA, hf_subsets=["catalan"])
    grouping = CustomGrouping(
        name="Language",
        groups=(CustomGroup(label="Catalan", tasks=[catalan]),),
    )
    frame = pl.DataFrame(
        [
            (FULL_MODEL, CATALONIA, "catalan", "test", 0.3),
            (FULL_MODEL, CATALONIA, "catalan", "validation", 0.1),
            (PARTIAL_MODEL, CATALONIA, "catalan", "test", 0.7),
            (PARTIAL_MODEL, CATALONIA, "catalan", "validation", None),
            (PARTIAL_MODEL, BANKING77, "default", "test", 0.5),
        ],
        schema=["model_name", "task_name", "subset", "split", "score"],
        orient="row",
    )
    partial = frame.filter(pl.col("model_name") == PARTIAL_MODEL)
    for scores in (frame.drop_nulls(), partial, partial.drop_nulls()):
        summary = _create_summary_table(scores, aggregations=(aggregation, grouping))
        row = summary.df.filter(pl.col("Model") == PARTIAL_MODEL)
        assert row["__cg__Language::Catalan"].item() is None


@_skip_if_datasets_too_old
@pytest.mark.parametrize(
    "aggregation", [BenchmarkAggregation.MEAN_TASK, BenchmarkAggregation.MEAN_SUBSET]
)
@pytest.mark.parametrize(
    ("test_score", "validation_score", "expected"),
    [(None, None, None), (0.8, None, None), (0.8, 1.0, pytest.approx(0.7))],
)
def test_custom_group_whole_task_coverage(
    aggregation, test_score, validation_score, expected
):
    frame = pl.DataFrame(
        {
            "model_name": FULL_MODEL,
            "task_name": [BANKING77, POEM, POEM],
            "subset": "default",
            "split": ["test", "test", "validation"],
            "score": [0.5, test_score, validation_score],
        }
    ).drop_nulls()
    grouping = CustomGrouping(
        name="Coverage",
        groups=(
            CustomGroup(label="Mixed", tasks=mteb.get_tasks([BANKING77, POEM])),
            CustomGroup(label="Absent", tasks=[mteb.get_task(BORNHOLM)]),
        ),
    )
    summary = _create_summary_table(frame, aggregations=(aggregation, grouping))
    assert summary.df["__cg__Coverage::Mixed"].item() == expected
    assert summary.df["__cg__Coverage::Absent"].item() is None


@_skip_if_datasets_too_old
def test_custom_group_distinguishes_filtered_tasks_from_missing_scores():
    banking = mteb.get_task(BANKING77)
    catalan = mteb.get_task(CATALONIA, hf_subsets=["catalan"], eval_splits=["test"])
    grouping = CustomGrouping(
        name="Coverage",
        groups=(CustomGroup(label="Both", tasks=[mteb.get_task(CATALONIA), banking]),),
    )
    bench = mteb.Benchmark(
        name="filtered", tasks=[catalan, banking], aggregations=(grouping,)
    )
    frame = pl.DataFrame(
        {
            "model_name": [FULL_MODEL],
            "task_name": [CATALONIA],
            "subset": ["catalan"],
            "split": ["test"],
            "score": [0.7],
        }
    )
    col = "__cg__Coverage::Both"
    assert bench._create_summary_table(frame).df[col].item() is None
    selected = bench._custom_group_cells(task_names={CATALONIA})
    summary = bench._create_summary_table(frame, selected_cells=selected)
    assert summary.df[col].item() == pytest.approx(0.7)
