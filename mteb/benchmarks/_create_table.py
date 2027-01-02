from __future__ import annotations

import functools
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import polars as pl

from mteb.benchmarks._benchmark_metrics import _is_whole_task_ref
from mteb.benchmarks._bradley_terry import compute_bt_score
from mteb.benchmarks.benchmark import (
    _PRIMARY_METRIC_PRIORITY,
    BenchmarkAggregation,
    CustomGrouping,
)
from mteb.get_tasks import _TASKS_REGISTRY
from mteb.models.model_implementations import MODEL_REGISTRY


@dataclass(frozen=True, slots=True)
class SummaryTable:
    """Output of every ``_create_summary_table_*`` builder.

    Carries the polars frame *plus* pointers to which columns hold the rank
    and the means. Consumers (API, leaderboard) read via these pointers
    instead of guessing from column names. Empty-result builds set
    ``is_empty=True`` and consumers short-circuit.

    The column-name strings here are the actual names present in ``df`` —
    no renames happen at consumption time. Defaults match the most common
    builder shape (the default per-task pivot branch of ``_create_summary_table``).

    Attributes:
        df: The summary polars frame.
        rank_col: Column in ``df`` holding the integer rank (1 = best).
        primary_metric_col: Column in ``df`` holding the primary scalar metric
            the rank is based on — varies per builder ("Mean (Task)",
            "Mean (Subset)", "Mean (TaskType)", or "Mean (Public)").
        task_type_mean_col: Column holding the mean-over-per-type-means, or
            ``None`` when the builder doesn't compute one.
        mean_public_col: Public split column, or ``None`` when the primary
            metric IS the public mean (no separate breakdown).
        mean_private_col: Private split column, or ``None``.
        custom_group_cols: dimension name -> ordered polars column names
            (``__cg__{dimension}::{label}``) that dimension produced, or
            ``{}`` when no `CustomGrouping` was requested. Read explicitly
            by `mteb.api.aggregators` instead of being inferred by scanning
            `df.columns`, so custom-group columns never get conflated with
            the `TASK_TYPES` columns there.
        is_empty: True for the ``No results`` sentinel — consumers short-circuit.
    """

    df: pl.DataFrame
    rank_col: str = "Rank (Borda)"
    primary_metric_col: str = "Mean (Task)"
    task_type_mean_col: str | None = "Mean (TaskType)"
    mean_public_col: str | None = None
    mean_private_col: str | None = None
    custom_group_cols: dict[str, tuple[str, ...]] = field(default_factory=dict)
    is_empty: bool = False


def _no_results_summary() -> SummaryTable:
    """Empty-result sentinel returned by every builder when the input is empty."""
    return SummaryTable(df=_no_results_frame(), is_empty=True)


@functools.lru_cache(maxsize=4096)
def _training_datasets_cached(model_name: str) -> frozenset[str] | None:
    """Memoized training datasets (with similar tasks) for a model.

    The similar-task graph traversal in ``ModelMeta.get_training_datasets()`` is
    expensive and depends only on the model, so cache it per model name here at the
    leaderboard layer (rather than polluting ``ModelMeta``). Both the summary's
    zero-shot column and ``_filter_models``' zero-shot check share this cache.

    Reads ``MODEL_REGISTRY`` directly (skips the rename check + KeyError path in
    ``get_model_meta``) — this is a hot-path lookup.
    """
    meta = MODEL_REGISTRY.get(model_name)
    if meta is None:
        return None
    training_datasets = meta.get_training_datasets()
    if training_datasets is None:
        return None
    return frozenset(training_datasets)


@functools.lru_cache(maxsize=4096)
def _zero_shot_pct_cached(model_name: str, task_names: tuple[str, ...]) -> int | None:
    """Memoized zero-shot percentage for a model over the given task names."""
    if not task_names:
        return None
    training_datasets = _training_datasets_cached(model_name)
    if training_datasets is None:
        return None
    overlap = training_datasets & set(task_names)
    # integer division, as float division can round e.g. 45% down to 44%
    return 100 * (len(task_names) - len(overlap)) // len(task_names)


def _is_zero_shot_cached(
    model_name: str, task_name_set: set[str] | frozenset[str]
) -> bool | None:
    """Cached equivalent of ``ModelMeta.is_zero_shot_on(task_names)`` for the leaderboard.

    Returns True if the model was not trained on any of the given tasks, False if it
    was, or None when the model has no training-data info. Reuses
    :func:`_training_datasets_cached`, so repeat calls (e.g. across model-filter
    interactions) avoid recomputing the similar-task graph traversal.
    """
    if not task_name_set:
        return True
    training_datasets = _training_datasets_cached(model_name)
    if training_datasets is None:
        return None
    return not bool(training_datasets & task_name_set)


@functools.cache
def _no_results_frame() -> pl.DataFrame:
    """The placeholder frame returned when an empty selection would have no rows.

    Cached because the frame is shape/content-immutable and consumers only
    inspect it; allocating a fresh frame per empty-input call wastes work
    during warmup of newly-added (still-empty) benchmarks.
    """
    return pl.DataFrame({"No results": ["You can try relaxing your criteria"]})


def _skipna_false_mean(cols: list[str]) -> pl.Expr:
    """Row-wise mean that returns null if any of `cols` is null.

    Matches `pd.DataFrame.mean(axis=1, skipna=False)` semantics. Uses polars'
    native single-pass `mean_horizontal(ignore_nulls=False)` instead of the
    older two-pass `any_horizontal(is_null) + when/otherwise + mean_horizontal`
    pattern — same result, half the horizontal scans.
    """
    return pl.mean_horizontal(cols, ignore_nulls=False)


def _mean_or_null(cols: list[str], alias: str) -> pl.Expr:
    """Skipna-false mean, with a Float64-null fallback for an empty column list.

    `_skipna_false_mean([])` (and `pl.mean_horizontal([], ...)`) raises a
    `ComputeError` because polars can't infer the output row count from no
    inputs. This helper substitutes a typed all-null column of the right
    dtype so the surrounding `select` can stay branch-free when a partition
    (e.g. public/private) happens to be empty for this benchmark.
    """
    if cols:
        return _skipna_false_mean(cols).alias(alias)
    return pl.lit(None).cast(pl.Float64).alias(alias)


# Scores are rounded before models are ranked or compared, as means of the same scores summed
# in another order can differ in the last digits (0.455 and 0.45499999999999996)
_RANK_DECIMALS = 10


def _get_borda_rank(score_cols: list[str]) -> pl.Expr:
    """Borda rank for each row across ``score_cols``, as a polars expression.

    Wide-form implementation: per-column rank (higher score → lower rank
    number) converted to a borda count (``n - rank``), summed row-wise, and
    ranked again with ``method="min"``. The row count ``n`` comes from the
    evaluation context via ``pl.len()``.

    Used by :meth:`Benchmark.to_dataframe`, which starts from a wide pandas
    frame and benefits from the inline-expression form. All internal summary
    builders use :func:`_borda_rank_from_long` instead, which replaces the
    N-element horizontal-rank expression tree with a single window function
    over the partition column.
    """
    n = pl.len()
    return (
        pl.sum_horizontal(
            [
                n
                - pl.col(c)
                .round(_RANK_DECIMALS)
                .rank(method="average", descending=True)
                for c in score_cols
            ]
        )
        .rank(method="min", descending=True)
        .cast(pl.Int64)
    )


def _borda_rank_from_long(
    pl_df: pl.DataFrame,
    *,
    partition_col: str = "task_name",
    model_col: str = "model_name",
    score_col: str = "score",
    n_models: int | None = None,
) -> pl.DataFrame:
    """Long-form Borda rank — returns ``(model_name, "Rank (Borda)")``.

    When ``pl_df`` has an ``_experiment_id`` column, each experiment of a
    model is ranked as its own row and the result also has that column.

    Replaces the wide-form ``_get_borda_rank`` for callers with the long
    results frame. For a 100-task benchmark, the wide form builds a 100-node
    horizontal expression tree; this version uses a single ``rank().over()``
    window partitioned by ``task_name`` instead.

    Matches the wide-form semantics: each model earns
    ``n_models - rank_in_task`` points per task it ran (more wins = more
    points). Missing tasks contribute 0 (the model just has no row in that
    partition).

    ``n_models`` should equal the wide-form's ``pl.len()`` over the post-
    filter per_task / per_language frame — i.e. the count of models that
    survived the all-null-rows filter. Pass it explicitly when the long
    frame includes models that got filtered out of the wide pivot (e.g.
    per-language path where a model's entire language list explodes to
    null scores). When ``None``, defaults to ``pl_df``'s distinct model
    (and experiment) count, which matches when no models are all-null.
    """
    keys = [model_col]
    if _EXPERIMENT_ID_COL in pl_df.columns:
        keys.append(_EXPERIMENT_ID_COL)
    if n_models is None:
        n_models = pl_df.select(keys).n_unique()
    return (
        pl_df.lazy()
        .group_by([*keys, partition_col])
        .agg(pl.col(score_col).mean())
        .with_columns(
            pl.col(score_col)
            .round(_RANK_DECIMALS)
            .rank(method="average", descending=True)
            .over(partition_col)
            .alias("_r")
        )
        .group_by(keys)
        .agg((n_models - pl.col("_r")).sum().alias("_b"))
        .with_columns(
            pl.col("_b")
            .rank(method="min", descending=True)
            .cast(pl.Int64)
            .alias("Rank (Borda)")
        )
        .select(*keys, "Rank (Borda)")
        .collect()
    )


def _split_on_capital(s: str) -> str:
    """Splits on capital letters and joins with spaces

    Only spaces are inserted, so digits and brackets are kept, e.g. `Any2AnyRetrieval` becomes `Any2Any Retrieval`
    and `VisualSTS(eng)` becomes `Visual STS (eng)`.

    Returns:
        The input string split on capital letters and joined with spaces as a string.
    """
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=\w)(?=\()", " ", s)


def _format_n_parameters(n_parameters: float | None) -> float | None:
    """Convert a parameter count to billions with 1M-precision (7M -> 0.007, 1.5B -> 1.5, None -> None)."""
    if n_parameters is None:
        return None
    return round(float(n_parameters) / 1e9, 3)


def _format_max_tokens(max_tokens: float | None) -> int | None:
    if max_tokens is None or max_tokens == np.inf:
        return None
    return int(max_tokens)


def _get_embedding_size(embed_dim: int | Sequence[int] | None) -> int | None:
    if embed_dim is None:
        return None
    if isinstance(embed_dim, int):
        return int(embed_dim)
    if isinstance(embed_dim, Sequence) and len(embed_dim) > 0:
        return int(max(embed_dim))
    return None


_EXPERIMENT_ID_COL = "_experiment_id"


def _parse_experiment_kwargs(
    exp: str | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Parse one row's ``experiments`` value.

    A JSON string in current data, or a struct/dict in parquet pushed before the switch to
    JSON strings.
    """
    if not exp:
        return None
    return json.loads(exp) if isinstance(exp, str) else dict(exp)


def _ensure_experiment_id(pl_df: pl.DataFrame) -> pl.DataFrame:
    """Add a stable ``_experiment_id`` Utf8 column derived from ``experiments``.

    No-op when the column is already present. When the long frame has no
    ``experiments`` column (legacy parquet pre-experiments work) the col is
    added as empty strings so downstream group_by keys behave uniformly.
    """
    from mteb.models.model_meta import (
        _has_meaningful_value,
        _serialize_experiment_kwargs_to_name,
    )

    if _EXPERIMENT_ID_COL in pl_df.columns:
        return pl_df
    if "experiments" not in pl_df.columns:
        return pl_df.with_columns(pl.lit("").alias(_EXPERIMENT_ID_COL))

    def _ser(exp: str | dict[str, Any] | None) -> str:
        parsed = _parse_experiment_kwargs(exp)
        if not parsed:
            return ""
        clean = {k: v for k, v in parsed.items() if _has_meaningful_value(v)}
        if not clean:
            return ""
        return _serialize_experiment_kwargs_to_name(clean) or ""

    return pl_df.with_columns(
        pl.col("experiments")
        .map_elements(_ser, return_dtype=pl.Utf8)
        .fill_null("")
        .alias(_EXPERIMENT_ID_COL)
    )


def _scored(pl_df: pl.DataFrame) -> pl.DataFrame:
    """Rows with an actual score, dropping null- and NaN-scored placeholders."""
    return pl_df.filter(pl.col("score").is_not_null() & pl.col("score").is_not_nan())


def _unscored(pl_df: pl.DataFrame) -> pl.DataFrame:
    """The null- and NaN-scored placeholder rows, the complement of :func:`_scored`."""
    return pl_df.filter(pl.col("score").is_null() | pl.col("score").is_nan())


def _required_splits_per_task(pl_df: pl.DataFrame) -> pl.DataFrame:
    """``(task_name, _required_splits)`` — count of distinct splits observed for each task."""
    return pl_df.group_by("task_name").agg(
        pl.col("split").n_unique().alias("_required_splits")
    )


def _incomplete_task_pairs(
    pl_df: pl.DataFrame, selected: pl.DataFrame | None = None
) -> pl.DataFrame:
    """``(model_name, _experiment_id, task_name)`` triples that skipped a (subset, split) combo.

    A triple is incomplete if it has a placeholder row without a score, or fewer
    scored combos than ``selected`` requires for the task (or the product of
    observed subsets and splits in ``pl_df`` when ``selected`` is ``None``).
    Placeholder rows (from ``select_tasks`` or :func:`_pad_missing_scores`) keep
    the result the same when other models are filtered out of the frame.

    Coverage is judged per variant, not pooled across a model's base run and
    its experiment variants — those can evaluate different (subset, split)
    combos, and pooling by ``model_name`` alone would let one variant's full
    coverage mask another's partial coverage (or vice versa).
    """
    pl_df = _ensure_experiment_id(pl_df)
    keys = ["model_name", _EXPERIMENT_ID_COL, "task_name"]
    scored = _scored(pl_df)
    if selected is None:
        required = scored.group_by("task_name").agg(
            (pl.col("subset").n_unique() * pl.col("split").n_unique()).alias(
                "_required"
            )
        )
    else:
        required = selected.group_by("task_name").len("_required")
    have = scored.group_by(keys).agg(
        pl.struct("subset", "split").n_unique().alias("_have")
    )
    too_few = (
        have.join(required, on="task_name", how="left")
        .filter(pl.col("_have") < pl.col("_required"))
        .select(keys)
    )
    return pl.concat([too_few, _unscored(pl_df).select(keys)]).unique()


def _incomplete_subset_pairs(
    pl_df: pl.DataFrame, selected: pl.DataFrame | None = None
) -> pl.DataFrame:
    """``(model_name, _experiment_id, task_name, subset)`` missing an observed split.

    See :func:`_incomplete_task_pairs` for why coverage is judged per variant.
    """
    pl_df = _ensure_experiment_id(pl_df)
    keys = ["model_name", _EXPERIMENT_ID_COL, "task_name", "subset"]
    scored = _scored(pl_df)
    have = scored.group_by(keys).agg(pl.col("split").n_unique().alias("_have"))
    if selected is None:
        coverage = have.join(
            _required_splits_per_task(scored), on="task_name", how="left"
        )
    else:
        required = selected.group_by("task_name", "subset").len("_required_splits")
        coverage = have.join(required, on=["task_name", "subset"], how="left")
    too_few = coverage.filter(pl.col("_have") < pl.col("_required_splits")).select(keys)
    return pl.concat([too_few, _unscored(pl_df).select(keys)]).unique()


def _pad_missing_scores(pl_df: pl.DataFrame) -> pl.DataFrame:
    """Add a null-score row for each (split, subset) an incomplete run is missing.

    Call this on a frame with all models, before filtering any out. Otherwise a
    frame without placeholder rows loses the evidence that a split or subset is
    required when the only models that have it are filtered away.

    Args:
        pl_df: Long polars frame with at least ``model_name``, ``task_name``,
            ``split``, ``subset``, ``language`` and ``score`` columns.

    Returns:
        The frame with the placeholder rows appended.
    """
    if pl_df.is_empty() or "model_name" not in pl_df.columns:
        return pl_df
    df = _ensure_experiment_id(pl_df)
    incomplete = _incomplete_task_pairs(df)
    if incomplete.is_empty():
        return pl_df

    keys = ["model_name", _EXPERIMENT_ID_COL, "task_name"]
    scored = _scored(df)
    required = (
        scored.select("task_name", "split")
        .unique()
        .join(
            scored.group_by("task_name", "subset").agg(pl.col("language").first()),
            on="task_name",
        )
    )
    # One row per incomplete run and task supplies the remaining columns.
    templates = (
        df.join(incomplete, on=keys, how="semi")
        .unique(subset=keys, keep="first", maintain_order=True)
        .drop("split", "subset", "language", "score")
    )
    missing = (
        templates.join(required, on="task_name")
        .join(df, on=[*keys, "split", "subset"], how="anti")
        .with_columns(pl.lit(None, dtype=df.schema["score"]).alias("score"))
        .select(pl_df.columns)
    )
    return pl.concat([pl_df, missing])


def _null_incomplete_scores(
    long_df: pl.DataFrame, incomplete: pl.DataFrame, *, keys: Sequence[str]
) -> pl.DataFrame:
    """Null the ``score`` column for every row ``incomplete`` flags, joined on ``keys``.

    ``incomplete`` is the output of :func:`_incomplete_task_pairs`
    (``keys=("model_name", _EXPERIMENT_ID_COL, "task_name")``) or
    :func:`_incomplete_subset_pairs`
    (``keys=("model_name", _EXPERIMENT_ID_COL, "task_name", "subset")``). No-op
    (returns ``long_df`` unchanged) when nothing is incomplete — the common
    case for single-split tasks, which never appear in ``incomplete``.
    """
    if incomplete.is_empty():
        return long_df
    keys = list(keys)
    return (
        long_df.join(
            incomplete.with_columns(pl.lit(True).alias("_incomplete")),
            on=keys,
            how="left",
        )
        .with_columns(
            pl.when(pl.col("_incomplete").fill_null(False))
            .then(None)
            .otherwise(pl.col("score"))
            .alias("score")
        )
        .drop("_incomplete")
    )


def _build_per_task_pivot(
    pl_df: pl.DataFrame,
    required_cells: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, list[str]] | None:
    """Pivot the long results frame to one row per (model, variant) × one col per task.

    Returns ``(per_task, task_cols)`` or ``None`` for the three empty-input
    cases (empty frame, no ``model_name``, no tasks, or all-null rows).
    Pivot index is ``(model_name, _experiment_id)`` so experiment variants
    stay distinct rows, and partial (subset, split) coverage is nulled
    rather than silently averaged over (:func:`_null_incomplete_scores`).
    """
    if pl_df.is_empty() or "model_name" not in pl_df.columns:
        return None
    pl_df = _ensure_experiment_id(pl_df).with_columns(pl.col("score").fill_nan(None))
    per_task_long = pl_df.group_by(["model_name", _EXPERIMENT_ID_COL, "task_name"]).agg(
        pl.col("score").mean()
    )
    per_task_long = _null_incomplete_scores(
        per_task_long,
        _incomplete_task_pairs(pl_df, required_cells),
        keys=("model_name", _EXPERIMENT_ID_COL, "task_name"),
    )
    per_task = per_task_long.pivot(
        on="task_name", index=["model_name", _EXPERIMENT_ID_COL], values="score"
    )
    task_cols = [
        c for c in per_task.columns if c not in {"model_name", _EXPERIMENT_ID_COL}
    ]
    if not task_cols:
        return None
    per_task = per_task.filter(
        pl.any_horizontal([pl.col(c).is_not_null() for c in task_cols])
    )
    if per_task.is_empty():
        return None
    return per_task, task_cols


def _borda_rank_from_task_pivot(
    per_task: pl.DataFrame, task_cols: list[str]
) -> pl.DataFrame:
    """Rank the task scores that survived the pivot's coverage filters."""
    scores = per_task.unpivot(
        on=task_cols,
        index=["model_name", _EXPERIMENT_ID_COL],
        variable_name="task_name",
        value_name="score",
    ).drop_nulls("score")
    return _borda_rank_from_long(scores, n_models=per_task.height)


def _get_means_per_types(
    task_cols: list[str],
) -> tuple[list[pl.Expr], list[str]]:
    """Per-task-type mean expressions for a given task-column set.

    Returns ``(type_exprs, type_cols)``: a list of polars expressions (one per task
    type, each aliased with the raw CamelCase type name) and the matching
    column-name list. The expressions can be splatted into a ``select`` /
    ``with_columns`` on the wide task frame so we don't materialise an
    intermediate ``mean_per_type`` frame and don't need a join to bring the type
    means back into the summary pipeline. Means use ``skipna=False`` semantics
    (matches the prior pandas implementation). Humanising the column name for
    display (``BitextMining`` → ``Bitext Mining``) is the leaderboard styler's
    job — keeping the canonical name here means the API can use it as a key
    directly without round-tripping through ``_split_on_capital``.
    """
    task_names_per_type: dict[str, list[str]] = defaultdict(list)
    for task_name in task_cols:
        # Read from the registered class to skip instantiation (get_task() runs filter_languages()).
        task_type = _TASKS_REGISTRY[task_name].metadata.type
        task_names_per_type[task_type].append(task_name)

    type_cols: list[str] = []
    type_exprs: list[pl.Expr] = []
    for type_name, tasks in task_names_per_type.items():
        type_cols.append(type_name)
        type_exprs.append(_skipna_false_mean(tasks).alias(type_name))
    return type_exprs, type_cols


_CUSTOM_GROUP_COL_PREFIX = "__cg__"


@dataclass(frozen=True, slots=True)
class _ScopePivot:
    """One row per model, one column per ``f"{task}::{subset}::{split}"`` cell.

    Finer-grained than (and kept separate from) `MEAN_SUBSET`'s own
    `(task, subset)`-mean-over-splits pivot. Built only when a
    `CustomGrouping` has scoped (subset-/split-narrowed) task entries.
    """

    wide: pl.DataFrame
    cols: set[str]


def _build_per_scope_pivot(pl_df: pl.DataFrame) -> _ScopePivot | None:
    """Build the `(task, subset, split)`-grain pivot backing scoped `CustomGroup` entries.

    Deliberately skips `_null_incomplete_scores`: that policy nulls a model
    for not running every split of a subset, which doesn't apply here since
    a scoped entry only ever asks for the exact cells it names. A genuinely
    missing cell is still absent from the pivot and still nulls via
    `ignore_nulls=False` in :func:`_get_means_per_custom_group`.
    """
    if pl_df.is_empty() or "model_name" not in pl_df.columns:
        return None
    keys = ["model_name", _EXPERIMENT_ID_COL]
    per_scope_long = (
        _ensure_experiment_id(pl_df)
        .group_by([*keys, "task_name", "subset", "split"])
        .agg(pl.col("score").mean())
    )
    keyed = per_scope_long.with_columns(
        (pl.col("task_name") + "::" + pl.col("subset") + "::" + pl.col("split")).alias(
            "_tss"
        )
    )
    wide = keyed.pivot(on="_tss", index=keys, values="score")
    cols = set(wide.columns).difference(keys)
    if not cols:
        return None
    return _ScopePivot(wide=wide, cols=cols)


def _get_means_per_custom_group(
    observed_cells: set[tuple[str, str, str]],
    selected_cells: set[tuple[str, str, str]] | None,
    grouping: CustomGrouping,
) -> tuple[list[pl.Expr], list[str]]:
    """Per-custom-group mean expressions for one `CustomGrouping` dimension.

    Each entry contributes exactly one data point to its group's mean: a
    whole-task entry is `pl.col(name)`; a scoped entry is
    `pl.mean_horizontal(cells, ignore_nulls=False)` over just its own
    `(subset, split)` cells, nested into the group's outer mean so a
    many-cell entry can't outweigh a single-task one.
    """
    cols: list[str] = []
    exprs: list[pl.Expr] = []
    for group in grouping.groups:
        component_exprs: list[pl.Expr] = []
        for task_ref in group.tasks:
            name = task_ref.metadata.name
            cells = [
                (name, subset, split)
                for subset in task_ref.hf_subsets
                for split in task_ref.eval_splits
                if selected_cells is None or (name, subset, split) in selected_cells
            ]
            if not cells:
                continue
            if not observed_cells.issuperset(cells):
                component_exprs.append(pl.lit(None, dtype=pl.Float64))
            elif _is_whole_task_ref(task_ref):
                component_exprs.append(pl.col(name))
            else:
                cell_cols = ["::".join(cell) for cell in cells]
                component_exprs.append(
                    pl.mean_horizontal(cell_cols, ignore_nulls=False)
                )
        if not component_exprs:
            continue
        col = f"{_CUSTOM_GROUP_COL_PREFIX}{grouping.name}::{group.label}"
        cols.append(col)
        exprs.append(pl.mean_horizontal(component_exprs, ignore_nulls=False).alias(col))
    return exprs, cols


@functools.lru_cache(maxsize=1)
def _static_model_meta() -> dict[str, dict[str, Any]]:
    """Cached per-model metadata dict keyed by ``model_name``.

    Built once from ``MODEL_REGISTRY`` (which is static after import) so that
    repeat leaderboard renders reuse the same dict objects instead of
    re-constructing one per model on every call to :func:`_attach_model_metadata`.
    Zero-shot is not stored here — it depends on the active task set and is
    layered on per call.
    """
    return {
        name: {
            "Max Tokens": _format_max_tokens(m.max_tokens),
            "Embedding Dimensions": _get_embedding_size(m.embed_dim),
            "Total Parameters (B)": _format_n_parameters(m.n_parameters),
            "Active Parameters (B)": _format_n_parameters(m.n_active_parameters),
            "Release Date": str(m.release_date) if m.release_date else None,
            "_model_link": m.reference,
        }
        for name, m in MODEL_REGISTRY.items()
    }


@functools.cache
def _meta_df_no_zs() -> pl.DataFrame:
    """Polars frame view of :func:`_static_model_meta` — one row per registered model.

    Cached for the process lifetime; ``MODEL_REGISTRY`` is static after import.
    Used by :func:`_attach_model_metadata` for an inner join against the long
    results frame's model column — replaces the prior ``map_batches`` + Python
    per-row resolver loop.
    """
    return pl.DataFrame(
        [{"model_name": name, **meta} for name, meta in _static_model_meta().items()]
    )


@functools.lru_cache(maxsize=128)
def _meta_df_with_zs(task_names_key: tuple[str, ...]) -> pl.DataFrame:
    """Per-task-set meta frame with ``Zero-shot`` pre-computed.

    Cache size 128 ≈ benchmark count; each frame ~300 rows × 8 cols ≈ 10 KB.
    """
    return _meta_df_no_zs().with_columns(
        pl.col("model_name")
        .map_elements(
            lambda n: (
                -1
                if (z := _zero_shot_pct_cached(n, task_names_key)) is None
                else int(z)
            ),
            return_dtype=pl.Int64,
        )
        .alias("Zero-shot"),
    )


# Bradley-Terry rating and the bounds of its 95% bootstrap interval.
_BT_SCORE_COLS: tuple[str, str, str] = (
    "BT Score",
    "BT Score 95CI Lower",
    "BT Score 95CI Upper",
)


def _bt_score_frame(per_task: pl.DataFrame, task_cols: list[str]) -> pl.DataFrame:
    """``(model_name, _experiment_id) -> _BT_SCORE_COLS`` for the rows of ``per_task``.

    Rows are rated against each other, so the values depend on which models are in
    the frame. Null when there are fewer than two rows.
    """
    keys = ("model_name", _EXPERIMENT_ID_COL)
    scores = {
        (row[keys[0]], row[keys[1]]): {
            t: round(v, _RANK_DECIMALS) for t in task_cols if (v := row[t]) is not None
        }
        for row in per_task.iter_rows(named=True)
    }
    # A task nobody has a score for would tie every pair, so leave it out.
    ratings = compute_bt_score(scores, sorted({t for r in scores.values() for t in r}))
    results = [ratings.get(key) for key in scores]
    score_col, low_col, high_col = _BT_SCORE_COLS
    return pl.DataFrame(
        {
            keys[0]: [model for model, _ in scores],
            keys[1]: [experiment for _, experiment in scores],
            score_col: [r.score if r else None for r in results],
            low_col: [r.low if r else None for r in results],
            high_col: [r.high if r else None for r in results],
        },
        schema={
            keys[0]: per_task.schema[keys[0]],
            keys[1]: per_task.schema[keys[1]],
            **dict.fromkeys(_BT_SCORE_COLS, pl.Float64),
        },
    )


_STANDARD_META_COLS: tuple[str, ...] = (
    "Zero-shot",
    "Active Parameters (B)",
    "Total Parameters (B)",
    "Embedding Dimensions",
    "Max Tokens",
)


def _order_summary_cols(
    joint_table: pl.DataFrame,
    *,
    rank_col: str,
    mean_cols: Sequence[str],
    type_cols: Sequence[str],
    custom_group_cols: Sequence[str] = (),
    extra_trailing: Sequence[str] = (),
) -> pl.DataFrame:
    """Reorder ``joint_table`` into the canonical summary column layout.

    Layout: ``rank_col | Model | meta cols | BT score cols | mean_cols | type_cols |
    custom_group_cols | extra_trailing | Release Date``. Columns not present
    in ``joint_table`` are silently dropped — keeps the four
    ``_create_summary_table_*`` builders from each re-spelling the ordering.
    """
    ordering = [
        rank_col,
        "Model",
        _EXPERIMENT_ID_COL,
        *_STANDARD_META_COLS,
        *_BT_SCORE_COLS,
        *mean_cols,
        *type_cols,
        *custom_group_cols,
        *extra_trailing,
        "Release Date",
    ]
    return joint_table.select([c for c in ordering if c in joint_table.columns])


def _run_embedding_dims(pl_df: pl.DataFrame) -> pl.DataFrame | None:
    """``(model_name, _experiment_id) -> Embedding Dimensions`` for runs with their own ``embed_dim``.

    A run can override the registry's ``embed_dim`` (folded into ``experiments``
    by ``BenchmarkResults._build_pre_agg_df``); the model-level metadata join
    would otherwise show the default run's value for every run of the model.
    """
    if "experiments" not in pl_df.columns:
        return None
    runs = (
        _ensure_experiment_id(pl_df)
        .select("model_name", _EXPERIMENT_ID_COL, "experiments")
        .filter(pl.col("experiments").is_not_null())
        .unique(subset=["model_name", _EXPERIMENT_ID_COL])
    )
    dims = []
    for mn, eid, raw_exp in runs.iter_rows():
        exp = _parse_experiment_kwargs(raw_exp)
        if exp and exp.get("embed_dim") is not None:
            dims.append((mn, eid, _get_embedding_size(exp.get("embed_dim"))))
    return pl.DataFrame(
        dims,
        schema={
            "model_name": pl.Utf8,
            _EXPERIMENT_ID_COL: pl.Utf8,
            "_run_embed_dim": pl.Int64,
        },
        orient="row",
    )


def _attach_model_metadata(
    joint_table: pl.DataFrame,
    task_names_key: tuple[str, ...] | None = None,
    run_embedding_dims: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Filter to models with valid metadata and attach the standard summary columns.

    Inner-joins meta columns (``Max Tokens``, ``Embedding Dimensions``, ``Total/Active
    Parameters (B)``, ``Release Date``) onto ``joint_table`` (which must have a
    ``model_name`` column), renames it to ``Model`` keeping the canonical
    ``org/name`` identifier, and optionally adds a ``Zero-shot`` column when
    ``task_names_key`` is provided. Presentation concerns (markdown links,
    short-name shortening) are handled by the leaderboard styler.

    Implemented as a native polars inner join against a pre-built metadata
    frame — replaces the prior ``map_batches`` + per-row Python resolver,
    saving ~300 Python calls and ~300 dict allocations per build.
    """
    meta_df = (
        _meta_df_no_zs() if task_names_key is None else _meta_df_with_zs(task_names_key)
    )
    joined = joint_table.join(meta_df, on="model_name", how="inner")
    if run_embedding_dims is not None and not run_embedding_dims.is_empty():
        joined = (
            joined.join(
                run_embedding_dims,
                on=["model_name", _EXPERIMENT_ID_COL],
                how="left",
            )
            .with_columns(
                pl.coalesce(
                    pl.col("_run_embed_dim").cast(pl.Int64),
                    pl.col("Embedding Dimensions").cast(pl.Int64),
                ).alias("Embedding Dimensions")
            )
            .drop("_run_embed_dim")
        )
    return joined.drop("_model_link").rename({"model_name": "Model"})


@dataclass(frozen=True, slots=True)
class _SummaryMetadata:
    """Column pointers and default sort decision for a SummaryTable.

    Built once by
    [_summary_metadata][mteb.benchmarks._create_table._summary_metadata] from
    the benchmark's `aggregations`; consumed by
    [_finalize_summary][mteb.benchmarks._create_table._finalize_summary] to
    populate the canonical column order and the
    [SummaryTable][mteb.benchmarks._create_table.SummaryTable] pointers
    without re-deriving the same decisions inline.

    Attributes:
        mean_cols: Mean column names to surface, in display order.
        primary_metric_col: Column the rank is built on top of.
        task_type_mean_col: `"Mean (TaskType)"` when surfaced, else `None`.
        mean_public_col: `"Mean (Public)"` when surfaced as the public split
            of `Mean (Task)` (Vidore case), else `None` — when the public
            mean IS the primary metric (RTEB before the issue-3902 collapse)
            the split breakdown vanishes.
        mean_private_col: `"Mean (Private)"` when surfaced, else `None`.
        default_sort: Column to sort by when the caller's `sort_by` is
            `None` — `"Mean (Subset)"` for subset-weighted benchmarks (HUME)
            and `"Rank (Borda)"` otherwise.
    """

    mean_cols: tuple[str, ...]
    primary_metric_col: str
    task_type_mean_col: str | None
    mean_public_col: str | None
    mean_private_col: str | None
    default_sort: str


def _summary_metadata(
    aggregations: Sequence[BenchmarkAggregation],
) -> _SummaryMetadata:
    """Decide which mean columns to surface for the given aggregations.

    Single source for what's a derivative of `aggregations` alone:
    display-order `mean_cols`, `primary_metric_col` (via
    [_PRIMARY_METRIC_PRIORITY][mteb.benchmarks.benchmark._PRIMARY_METRIC_PRIORITY]),
    the three pointer columns (`task_type_mean_col` / `mean_public_col` /
    `mean_private_col`), and the `default_sort` column. Pulling these out of
    [_create_summary_table][mteb.benchmarks._create_table._create_summary_table]
    makes the table-build path linear and keeps the "what columns mean what"
    logic next to the enum spec.
    """
    has = set(aggregations)
    public_private = BenchmarkAggregation.PUBLIC_PRIVATE in has
    mean_task = BenchmarkAggregation.MEAN_TASK in has

    # Names from the enum spec — single source of truth for column literals.
    (mean_task_type_col,) = BenchmarkAggregation.MEAN_TASK_TYPE.summary_columns
    public_col, private_col = BenchmarkAggregation.PUBLIC_PRIVATE.summary_columns
    (mean_subset_col,) = BenchmarkAggregation.MEAN_SUBSET.summary_columns

    return _SummaryMetadata(
        mean_cols=tuple(
            col
            for agg in BenchmarkAggregation
            if agg in has
            for col in agg.summary_columns
        ),
        primary_metric_col=next(
            (
                agg.summary_columns[0]
                for agg in _PRIMARY_METRIC_PRIORITY
                if agg in has and agg.summary_columns
            ),
            "Rank (Borda)",
        ),
        task_type_mean_col=(
            mean_task_type_col if BenchmarkAggregation.MEAN_TASK_TYPE in has else None
        ),
        # `Mean (Public)` is surfaced as a split breakdown only when
        # `Mean (Task)` is the primary — otherwise the public mean IS the
        # primary and the breakdown collapses.
        mean_public_col=public_col if (public_private and mean_task) else None,
        mean_private_col=private_col if public_private else None,
        default_sort=(
            mean_subset_col
            if BenchmarkAggregation.MEAN_SUBSET in has
            else "Rank (Borda)"
        ),
    )


def _finalize_summary(
    joint_table: pl.DataFrame,
    *,
    task_cols: list[str],
    type_cols: list[str],
    metadata: _SummaryMetadata,
    sort_by: str | Sequence[str] | None,
    rank_column_name: str | None,
    custom_group_cols_by_dim: dict[str, list[str]] | None = None,
    run_embedding_dims: pl.DataFrame | None = None,
) -> SummaryTable:
    """Attach model metadata, sort, rank, order columns, wrap in SummaryTable.

    Args:
        joint_table: Polars frame holding the per-model joint columns
            (model_name + mean / per-type cols + ``Rank (Borda)``).
        task_cols: Raw task column names — passed to the model-metadata join
            so the cached ``Zero-shot`` column is keyed against the right set.
        type_cols: Per-task-type mean column names to surface after the
            means. Empty list hides them entirely.
        metadata: Column pointers + default sort (see
            [_SummaryMetadata][mteb.benchmarks._create_table._SummaryMetadata]).
        sort_by: Sort column(s). ``None`` sorts by ``metadata.default_sort``
            (``"Rank (Borda)"`` ascending, anything else descending). A
            string or sequence sorts by those columns descending and adds a
            1-indexed rank column named ``rank_column_name`` (default
            ``"Rank"``); ``Rank (Borda)`` stays as a trailing column.
        rank_column_name: Name for the 1-indexed rank column added when
            ``sort_by`` is set. Falls back to ``"Rank"`` when ``None``.
        custom_group_cols_by_dim: dimension name -> ordered custom-group
            column names, surfaced after ``type_cols``. Empty/``None`` hides
            them entirely (mirrors ``type_cols``).
        run_embedding_dims: ``(model_name, _experiment_id) -> Embedding
            Dimensions`` for runs with their own ``embed_dim``, see
            [_run_embedding_dims][mteb.benchmarks._create_table._run_embedding_dims].
            ``None`` keeps the model-level value for every run.

    Returns:
        SummaryTable: Ready-to-style summary with metadata attached and
            columns laid out in the canonical order.
    """
    joint_table = _attach_model_metadata(
        joint_table,
        task_names_key=tuple(sorted(task_cols)),
        run_embedding_dims=run_embedding_dims,
    )
    if sort_by is not None:
        sort_cols = [sort_by] if isinstance(sort_by, str) else list(sort_by)
        rank_col = rank_column_name or "Rank"
        joint_table = joint_table.sort(
            sort_cols, descending=True, nulls_last=True
        ).with_columns((pl.int_range(0, pl.len()) + 1).cast(pl.Int64).alias(rank_col))
        extra_trailing: tuple[str, ...] = ("Rank (Borda)",)
    else:
        default_sort = metadata.default_sort
        joint_table = joint_table.sort(
            default_sort,
            descending=default_sort != "Rank (Borda)",
            nulls_last=True,
        )
        rank_col = "Rank (Borda)"
        extra_trailing = ()

    custom_group_cols_by_dim = custom_group_cols_by_dim or {}
    flat_custom_group_cols = [
        c for cols in custom_group_cols_by_dim.values() for c in cols
    ]

    return SummaryTable(
        df=_order_summary_cols(
            joint_table,
            rank_col=rank_col,
            mean_cols=metadata.mean_cols,
            type_cols=type_cols,
            custom_group_cols=flat_custom_group_cols,
            extra_trailing=extra_trailing,
        ),
        rank_col=rank_col,
        primary_metric_col=metadata.primary_metric_col,
        task_type_mean_col=metadata.task_type_mean_col,
        mean_public_col=metadata.mean_public_col,
        mean_private_col=metadata.mean_private_col,
        custom_group_cols={
            dim: tuple(cols) for dim, cols in custom_group_cols_by_dim.items()
        },
    )


def _create_summary_table(  # noqa: PLR0914
    pl_df: pl.DataFrame,
    *,
    aggregations: Sequence[BenchmarkAggregation | CustomGrouping] | None = None,
    selected_cells: set[tuple[str, str, str]] | None = None,
    required_cells: pl.DataFrame | None = None,
    sort_by: str | Sequence[str] | None = None,
    rank_column_name: str | None = None,
) -> SummaryTable:
    """Build the leaderboard summary table for a benchmark.

    Computes every candidate mean column up-front, then drops the ones not
    requested by ``aggregations``. Stays in polars throughout (aggregation,
    pivot, type-means, Borda, metadata join, sort) — the leaderboard converts
    to pandas only at the styling boundary.

    Always produced: `BT Score`, `BT Score 95CI Lower` and `BT Score 95CI Upper`,
    a Bradley-Terry rating of the models in `pl_df` against each other with its 95%
    bootstrap interval (see
    [compute_bt_score][mteb.benchmarks._bradley_terry.compute_bt_score]).

    Candidate columns produced (kept or dropped based on `aggregations`):

    - `Mean (Task)` — sample-weighted mean across tasks
        ([MEAN_TASK][mteb.benchmarks.benchmark.BenchmarkAggregation.MEAN_TASK]).
    - `Mean (TaskType)` — mean of per-task-type means
        ([MEAN_TASK_TYPE][mteb.benchmarks.benchmark.BenchmarkAggregation.MEAN_TASK_TYPE]).
    - One column per task type (e.g. `Retrieval`, `Classification`)
        ([TASK_TYPES][mteb.benchmarks.benchmark.BenchmarkAggregation.TASK_TYPES]).
    - `Mean (Public)` / `Mean (Private)` — public/private split, computed
        when the long frame carries `is_public` and kept when
        [PUBLIC_PRIVATE][mteb.benchmarks.benchmark.BenchmarkAggregation.PUBLIC_PRIVATE]
        is requested.
    - `Mean (Subset)` — subset-weighted mean across `(task, subset)` pairs,
        only computed when
        [MEAN_SUBSET][mteb.benchmarks.benchmark.BenchmarkAggregation.MEAN_SUBSET]
        is in `aggregations` (needs the `subset` column).

    Args:
        pl_df: Long polars frame with at least `model_name`, `task_name`,
            and `score` columns. `is_public` (optional) enables the
            public/private split; `subset` (required for `MEAN_SUBSET`)
            enables subset-weighted aggregation.
        aggregations: Sequence of
            [BenchmarkAggregation][mteb.benchmarks.benchmark.BenchmarkAggregation]
            members mixed freely with
            [CustomGrouping][mteb.benchmarks.benchmark.CustomGrouping] instances
            (forwarded from
            [Benchmark.aggregations][mteb.benchmarks.benchmark.Benchmark.aggregations]).
            Defaults to `(MEAN_TASK, MEAN_TASK_TYPE, TASK_TYPES)`. Each
            `CustomGrouping` present adds one mean column per group, namespaced
            `__cg__{dimension}::{label}` (see
            [_get_means_per_custom_group][mteb.benchmarks._create_table._get_means_per_custom_group]).
        selected_cells: Benchmark cells retained by explicit filters. Missing scores
            inside this selection still invalidate a custom group.
        required_cells: Selected (task_name, subset, split) combinations for repeated tasks.
        sort_by: Column(s) to sort rows by. `None` sorts by the default
            (`Mean (Subset)` when `MEAN_SUBSET` is requested, else
            `Rank (Borda)`). A string or sequence of strings sorts by those
            columns descending and adds a 1-indexed rank column named
            `rank_column_name` — `Rank (Borda)` stays as a trailing column.
        rank_column_name: Name for the 1-indexed rank column added when
            `sort_by` is set. Falls back to `"Rank"` when `None`.

    Returns:
        SummaryTable: One row per model — meta cols, the mean columns
            requested by `aggregations`, and a rank column.
            `primary_metric_col` points at the column the rank is built on
            top of so consumers don't have to guess.
    """
    if aggregations is None:
        aggregations = (
            BenchmarkAggregation.MEAN_TASK,
            BenchmarkAggregation.MEAN_TASK_TYPE,
            BenchmarkAggregation.TASK_TYPES,
        )
    if pl_df.is_empty() or "model_name" not in pl_df.columns:
        return _no_results_summary()
    # Rank, rate and check coverage over only the models _attach_model_metadata keeps.
    pl_df = pl_df.join(_meta_df_no_zs(), on="model_name", how="semi")
    if pl_df.is_empty():
        return _no_results_summary()

    enum_aggregations = [a for a in aggregations if isinstance(a, BenchmarkAggregation)]
    custom_groupings = [a for a in aggregations if isinstance(a, CustomGrouping)]

    want_task_types = BenchmarkAggregation.TASK_TYPES in aggregations
    want_subset = BenchmarkAggregation.MEAN_SUBSET in aggregations

    # --- per-task wide frame (always carries is_public when present) ---
    has_is_public = "is_public" in pl_df.columns
    per_task_aggs = [pl.col("score").mean()]
    if has_is_public:
        per_task_aggs.append(pl.col("is_public").first())
    pl_df = _ensure_experiment_id(pl_df).with_columns(pl.col("score").fill_nan(None))
    per_task_long = pl_df.group_by(
        ["model_name", _EXPERIMENT_ID_COL, "task_name"], maintain_order=True
    ).agg(*per_task_aggs)
    per_task_long = _null_incomplete_scores(
        per_task_long,
        _incomplete_task_pairs(pl_df, required_cells),
        keys=("model_name", _EXPERIMENT_ID_COL, "task_name"),
    )
    per_task = per_task_long.pivot(
        on="task_name", index=["model_name", _EXPERIMENT_ID_COL], values="score"
    )
    if required_cells is not None:
        missing = set(required_cells["task_name"]) - set(per_task.columns)
        per_task = per_task.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(name) for name in sorted(missing)
        )
    task_cols = [
        c for c in per_task.columns if c not in {"model_name", _EXPERIMENT_ID_COL}
    ]
    if not task_cols:
        return _no_results_summary()
    per_task = per_task.filter(
        pl.any_horizontal([pl.col(c).is_not_null() for c in task_cols])
    )
    if per_task.is_empty():
        return _no_results_summary()

    # --- public/private task partitions (treat all-public when missing) ---
    is_public_by_task: dict[str, bool] = (
        dict(per_task_long.select("task_name", "is_public").unique().iter_rows())
        if has_is_public
        else {}
    )
    public_present = [c for c in task_cols if is_public_by_task.get(c, True)]
    private_present = [c for c in task_cols if not is_public_by_task.get(c, True)]

    # --- compute every candidate column up-front ---
    # Column names come from the enum spec so adding/renaming an aggregation
    # only has to touch ``_AGGREGATION_SUMMARY_COLUMNS``.
    (mean_task_col,) = BenchmarkAggregation.MEAN_TASK.summary_columns
    (mean_task_type_col,) = BenchmarkAggregation.MEAN_TASK_TYPE.summary_columns
    public_col, private_col = BenchmarkAggregation.PUBLIC_PRIVATE.summary_columns

    type_exprs, type_cols = _get_means_per_types(task_cols)

    scoped_task_names = {
        task_ref.metadata.name
        for grouping in custom_groupings
        if grouping.has_scoped_refs
        for group in grouping.groups
        for task_ref in group.tasks
        if not _is_whole_task_ref(task_ref)
    }
    scope_pivot = (
        _build_per_scope_pivot(
            pl_df.filter(pl.col("task_name").is_in(scoped_task_names))
        )
        if scoped_task_names
        else None
    )

    custom_group_exprs: list[pl.Expr] = []
    custom_group_cols_by_dim: dict[str, list[str]] = {}
    observed_cells: set[tuple[str, str, str]] = set()
    if custom_groupings:
        observed_cells.update(
            _scored(pl_df).select("task_name", "subset", "split").unique().iter_rows()
        )
    for grouping in custom_groupings:
        exprs, cols = _get_means_per_custom_group(
            observed_cells, selected_cells, grouping
        )
        custom_group_exprs.extend(exprs)
        if grouping.name in custom_group_cols_by_dim:
            raise ValueError(
                f"Duplicate CustomGrouping.name detected: {grouping.name!r}. "
                "Custom grouping names must be unique within a benchmark."
            )
        custom_group_cols_by_dim[grouping.name] = cols

    joint_table = per_task.select(
        "model_name",
        _EXPERIMENT_ID_COL,
        *type_exprs,
        _skipna_false_mean(task_cols).alias(mean_task_col),
        _mean_or_null(public_present, public_col),
        _mean_or_null(private_present, private_col),
    ).with_columns(_skipna_false_mean(type_cols).alias(mean_task_type_col))

    if custom_group_exprs:
        keys = ["model_name", _EXPERIMENT_ID_COL]
        custom_group_source = (
            per_task.join(scope_pivot.wide, on=keys, how="left")
            if scope_pivot is not None
            else per_task
        )
        custom_group_table = custom_group_source.select(*keys, *custom_group_exprs)
        joint_table = joint_table.join(custom_group_table, on=keys, how="left")

    # Mean (Subset) + subset-partition Borda only when the benchmark actually
    # wants subset weighting — costs an extra group_by we'd otherwise skip.
    if want_subset:
        (mean_subset_col,) = BenchmarkAggregation.MEAN_SUBSET.summary_columns
        per_subset_long = pl_df.group_by(
            ["model_name", _EXPERIMENT_ID_COL, "task_name", "subset"]
        ).agg(pl.col("score").mean())
        per_subset_long = _null_incomplete_scores(
            per_subset_long,
            _incomplete_subset_pairs(pl_df, required_cells),
            keys=("model_name", _EXPERIMENT_ID_COL, "task_name", "subset"),
        )
        # A model has no row for a (task, subset) pair it never ran, so count the
        # pairs as well: one missing pair nulls the mean, like a null score does.
        expected = required_cells if required_cells is not None else _scored(pl_df)
        n_subsets = expected.select("task_name", "subset").n_unique()
        subset_mean = per_subset_long.group_by(["model_name", _EXPERIMENT_ID_COL]).agg(
            pl.when(pl.col("score").is_null().any() | (pl.len() < n_subsets))
            .then(None)
            .otherwise(pl.col("score").mean())
            .alias(mean_subset_col)
        )
        joint_table = joint_table.join(
            subset_mean, on=["model_name", _EXPERIMENT_ID_COL], how="left"
        )
        visible_subsets = per_subset_long.join(
            per_task.select("model_name", _EXPERIMENT_ID_COL),
            on=["model_name", _EXPERIMENT_ID_COL],
            how="semi",
        )
        keyed = visible_subsets.with_columns(
            (pl.col("task_name") + "::" + pl.col("subset")).alias("_ts")
        )
        borda_df = _borda_rank_from_long(
            keyed, partition_col="_ts", n_models=per_task.height
        )
    else:
        borda_df = _borda_rank_from_task_pivot(per_task, task_cols)

    joint_table = joint_table.join(
        borda_df, on=["model_name", _EXPERIMENT_ID_COL], how="left"
    ).join(
        _bt_score_frame(per_task, task_cols),
        on=["model_name", _EXPERIMENT_ID_COL],
        how="left",
    )

    drop_cols: list[str] = []
    for agg in BenchmarkAggregation:
        if agg in enum_aggregations:
            continue
        if agg is BenchmarkAggregation.TASK_TYPES:
            drop_cols.extend(type_cols)
        else:
            drop_cols.extend(agg.summary_columns)
    if drop_cols:
        joint_table = joint_table.drop(drop_cols, strict=False)

    return _finalize_summary(
        joint_table,
        task_cols=task_cols,
        type_cols=type_cols if want_task_types else [],
        metadata=_summary_metadata(enum_aggregations),
        sort_by=sort_by,
        rank_column_name=rank_column_name,
        custom_group_cols_by_dim=custom_group_cols_by_dim,
        run_embedding_dims=_run_embedding_dims(pl_df),
    )


def _create_per_task_table_from_benchmark_results(
    pl_df: pl.DataFrame,
    *,
    pivot: tuple[pl.DataFrame, list[str]] | None = None,
) -> pl.DataFrame:
    """Create per-task table from a long polars pre-aggregation frame.

    All aggregation, ranking, and sorting runs in polars; the result is converted to
    pandas only at the return boundary (the leaderboard's Styler is pandas-based).

    Args:
        pl_df: Long polars frame with at least ``model_name``, ``task_name``,
            and ``score`` columns.
        pivot: Pre-computed (per_task, task_cols) shared with
            [_create_summary_table][mteb.benchmarks._create_table._create_summary_table].

    Returns:
        DataFrame with per-task scores, ready for styling in the leaderboard.
    """
    if pivot is None:
        pivot = _build_per_task_pivot(pl_df)
    if pivot is None:
        return _no_results_frame()
    per_task, task_cols = pivot

    borda_df = _borda_rank_from_task_pivot(per_task, task_cols)
    select_cols = ["Model"]
    if _EXPERIMENT_ID_COL in per_task.columns:
        select_cols.append(_EXPERIMENT_ID_COL)
    return (
        per_task.join(borda_df, on=["model_name", _EXPERIMENT_ID_COL], how="left")
        .sort("Rank (Borda)")
        .rename({"model_name": "Model"})
        .select([*select_cols, *task_cols])
    )


def _create_per_language_table_from_benchmark_results(
    pl_df: pl.DataFrame,
    language_view: list[str] | Literal["all"],
    required_cells: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Create per-language table from a long polars pre-aggregation frame.

    Returns one row per model and experiment, with one score column per language.
    A language score is the mean over tasks of the mean over each task's
    (subset, split) scores in that language. A task the model and experiment
    only partly covered is left out of their language means, as in the per-task
    table.

    Args:
        pl_df: Long polars frame with at least ``model_name``, ``task_name``,
            ``split``, ``subset``, ``language`` (list[str]) and ``score`` columns.
        language_view: List of languages to include, or ``"all"`` for every language
            present in the results.
        required_cells: Selected (task_name, subset, split) combinations for repeated tasks.

    Returns:
        DataFrame with per-language scores, ready for styling in the leaderboard.
    """
    if language_view != "all" and not isinstance(language_view, list):
        raise ValueError("language_view must be a list of languages or 'all'")

    if pl_df.is_empty() or "model_name" not in pl_df.columns:
        return _no_results_frame()

    # Lazy pipeline so polars can fuse explode + filter + group_by. Project only
    # the columns we need so the explode has narrower rows. When a language subset
    # is selected, push the predicate *before* the explode by keeping only rows
    # whose language list intersects the selection — this avoids materialising
    # exploded rows we'll discard.
    keys = ["model_name", _EXPERIMENT_ID_COL]
    pl_df = _ensure_experiment_id(pl_df)
    pl_df = _null_incomplete_scores(
        pl_df, _incomplete_task_pairs(pl_df, required_cells), keys=(*keys, "task_name")
    )
    lazy = pl_df.lazy().select(*keys, "task_name", "language", "score")
    if language_view != "all":
        lazy = lazy.filter(
            pl.col("language").list.eval(pl.element().is_in(language_view)).list.any()
        )
    lazy = (
        lazy.with_columns(pl.col("language").list.unique())
        .explode("language")
        .drop_nulls("language")
    )
    if language_view != "all":
        lazy = lazy.filter(pl.col("language").is_in(language_view))
    # Streaming engine handles the explode → group_by chain on tens of millions of
    # post-explode rows ~3-4× faster than the default in-memory engine here.
    lang_df = (
        lazy.group_by([*keys, "language", "task_name"])
        .agg(pl.col("score").mean())
        .group_by([*keys, "language"])
        .agg(pl.col("score").mean())
        .collect(engine="streaming")
    )
    if lang_df.is_empty():
        return _no_results_frame()

    per_language = lang_df.pivot(on="language", index=keys, values="score")
    lang_cols = [c for c in per_language.columns if c not in keys]
    if not lang_cols:
        return _no_results_frame()
    per_language = per_language.filter(
        pl.any_horizontal([pl.col(c).is_not_null() for c in lang_cols])
    )
    if per_language.is_empty():
        return _no_results_frame()

    if len(lang_cols) == 1:
        per_language = per_language.sort(lang_cols[0], descending=True, nulls_last=True)
    else:
        # Long-form Borda over the (model, language) aggregate: single
        # window-rank instead of an N-column horizontal expression tree
        # (matters for multilingual benchmarks with ~80 language columns).
        # ``n_models = per_language.height`` matches the wide-form's
        # ``pl.len()`` — lang_df may contain models whose aggregated scores
        # are all null and got dropped from per_language.
        borda_df = _borda_rank_from_long(
            lang_df.drop_nulls("score"),
            partition_col="language",
            score_col="score",
            n_models=per_language.height,
        )
        per_language = (
            per_language.join(borda_df, on=keys, how="left")
            .sort("Rank (Borda)")
            .drop("Rank (Borda)")
        )

    return per_language.rename({"model_name": "Model"}).select(
        "Model", _EXPERIMENT_ID_COL, *lang_cols
    )
