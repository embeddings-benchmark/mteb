from __future__ import annotations

import asyncio
import functools
import logging
from typing import TYPE_CHECKING, Any

import polars as pl

import mteb
from mteb.api.adapters import (
    benchmark_to_schema,
    model_meta_to_schema,
    run_model_meta_to_schema,
    scoped_task_meta_schema,
    task_to_meta_schema,
)
from mteb.api.modality_results import (
    export_modality_results,
    is_modality_experiment,
    preserve_modality_revisions,
    run_revisions,
    validate_modality_coverage,
)
from mteb.api.schemas import (
    BenchmarkLeadersSchema,
    BenchmarkPerLanguageRowSchema,
    BenchmarkPerLanguageSchema,
    BenchmarkSummarySchema,
    BucketLeaderSchema,
    CustomGroupingSchema,
    CustomGroupSchema,
    LeaderModelSchema,
    LeaderRowSchema,
    ModelScoreRowSchema,
    ModelScoresSchema,
    SummaryRowSchema,
    TaskScoreRowSchema,
    TaskScoresSchema,
)
from mteb.benchmarks._benchmark_metrics import (
    _is_whole_task_ref,
    _recompute_lenient_means,
)
from mteb.benchmarks._create_table import (
    _BT_SCORE_COLS,
    _CUSTOM_GROUP_COL_PREFIX,
    _EXPERIMENT_ID_COL,
    _ensure_experiment_id,
    _format_max_tokens,
)
from mteb.benchmarks.benchmark import CustomGrouping
from mteb.get_tasks import _TASKS_REGISTRY
from mteb.languages import language_label
from mteb.models.model_implementations import MODEL_REGISTRY
from mteb.models.model_meta import _has_meaningful_value

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mteb.api.schemas import (
        BenchmarkSchema,
        TaskMetaSchema,
    )
    from mteb.benchmarks._create_table import SummaryTable
    from mteb.benchmarks.benchmark import Benchmark
    from mteb.cache.result_cache import ResultCache

logger = logging.getLogger(__name__)

_SUMMARY_META_COLS = frozenset(
    {
        "Rank (Borda)",
        "Rank (Mean Task)",
        "Rank",
        "Model",
        "_experiment_id",
        "Zero-shot",
        "Active Parameters (B)",
        "Total Parameters (B)",
        "Embedding Dimensions",
        "Max Tokens",
        *_BT_SCORE_COLS,
        "Mean (Task)",
        "Mean (TaskType)",
        "Mean (Subset)",
        "Mean (Public)",
        "Mean (Private)",
        "Release Date",
    }
)


def _empty_summary(
    bench_name: str,
    bench_schema: BenchmarkSchema,
    tasks_meta: list[TaskMetaSchema],
) -> BenchmarkSummarySchema:
    """Empty-row summary for early-return paths."""
    return BenchmarkSummarySchema(
        benchmark_name=bench_name,
        task_types=bench_schema.task_types,
        tasks=bench_schema.tasks,
        tasks_meta=tasks_meta,
        rows=[],
        aggregations=bench_schema.aggregations,
        custom_groupings=bench_schema.custom_groupings,
        show_zero_shot=bench_schema.show_zero_shot,
    )


def _per_task_rows_and_cols(
    per_task_pl: pl.DataFrame,
) -> tuple[dict[tuple[str, str], dict[str, float]], list[str]]:
    """Return ``({(model, experiment_id) -> {task: score}}, task_cols)``; both empty on sentinel frame."""
    if "No results" in per_task_pl.columns or "Model" not in per_task_pl.columns:
        return {}, []
    meta_cols = {"Model", "_experiment_id"}
    task_cols = [c for c in per_task_pl.columns if c not in meta_cols]
    rows: dict[tuple[str, str], dict[str, float]] = {}
    for prow in per_task_pl.iter_rows(named=True):
        key = (prow["Model"], prow.get("_experiment_id") or "")
        rows[key] = {col: float(v) for col in task_cols if (v := prow[col]) is not None}
    return rows, task_cols


@functools.lru_cache(maxsize=128)
def _trained_on_map_cached(bench_name: str) -> dict[str, tuple[str, ...]]:
    """``model_name -> (task_name, ...)`` from the unfiltered per-benchmark frame.

    Why: ``trained_on`` is invariant under the language filter, so caching skips
    the polars groupby on filtered rebuilds.
    """
    from mteb.api.frames import _load_per_benchmark_frames

    frames, _ = _load_per_benchmark_frames()
    long_df = frames.get(bench_name)
    if long_df is None or "trained_on" not in long_df.columns:
        return {}
    grouped = (
        long_df.lazy()
        .filter(pl.col("trained_on"))
        .group_by("model_name")
        .agg(pl.col("task_name").unique().sort())
        .collect()
    )
    return {
        mn: tuple(tasks)
        for mn, tasks in zip(
            grouped["model_name"].to_list(), grouped["task_name"].to_list(), strict=True
        )
    }


@functools.lru_cache(maxsize=128)
def _benchmark_language_codes(bench_name: str) -> tuple[str, ...]:
    """Unique non-null language codes for ``bench_name``'s long frame."""
    from mteb.api.frames import _load_per_benchmark_frames

    frames, _ = _load_per_benchmark_frames()
    long_df = frames.get(bench_name)
    if long_df is None or "language" not in long_df.columns:
        return ()
    return tuple(
        long_df.lazy()
        .select(pl.col("language").explode().unique().drop_nulls())
        .collect(engine="streaming")["language"]
        .to_list()
    )


def _filter_long_df_by_languages(
    long_df: pl.DataFrame,
    languages: tuple[str, ...],
    bench_name: str,
) -> pl.DataFrame | None:
    """Filter ``long_df`` to rows whose ``language`` list intersects ``languages``.

    Returns ``None`` if no code in the data matched any pick. The frontend
    sends labels (``"English"``) but the frame holds codes (``"eng-Latn"``);
    a code matches if it OR ``language_label(code)`` is in the pick set.
    """
    if not languages or "language" not in long_df.columns:
        return long_df
    picked_set = set(languages)
    code_match = [
        c
        for c in _benchmark_language_codes(bench_name)
        if c in picked_set or language_label(c) in picked_set
    ]
    if not code_match:
        return None
    return long_df.filter(
        pl.col("language").list.eval(pl.element().is_in(code_match)).list.any()
    )


async def build_benchmark_summary(  # noqa: PLR0914
    name: str,
    cache: ResultCache,
    languages: tuple[str, ...] = (),
) -> BenchmarkSummarySchema:
    """Build the summary payload for one benchmark.

    When ``languages`` is non-empty the long frame is pre-filtered to subsets
    whose ``language`` list intersects the picks before the summary builders run.
    """
    from mteb.api.frames import _load_per_benchmark_frames

    bench = mteb.get_benchmark(name)
    bench_schema = benchmark_to_schema(bench)
    # Scoped: when a benchmark pins a shared task to specific languages
    # (e.g. MIRACL → ['eng']), per-task ``languages`` reflects that pin.
    tasks_meta: list[TaskMetaSchema] = [scoped_task_meta_schema(t) for t in bench.tasks]

    frames, _ = _load_per_benchmark_frames()
    long_df = frames.get(bench.name)
    if long_df is None:
        # Benchmark missing from the parquet cache (newly added).
        results = cache.load_results(
            tasks=bench, require_model_meta=True, load_experiments="match_name"
        )
        long_df = export_modality_results(results.select_tasks(bench.tasks))

    if long_df.is_empty() or "model_name" not in long_df.columns:
        return _empty_summary(bench.name, bench_schema, tasks_meta)

    long_df = preserve_modality_revisions(long_df)
    filtered = _filter_long_df_by_languages(long_df, languages, bench.name)
    if filtered is None:
        return _empty_summary(bench.name, bench_schema, tasks_meta)
    long_df = validate_modality_coverage(filtered, bench, languages)

    # The summary builder recomputes its own pivot (needs ``is_public`` column);
    # pre-compute the basic pivot only for the per-task table.
    pivot = await asyncio.to_thread(bench._build_per_task_pivot, long_df)
    summary, per_task_pl = await asyncio.gather(
        asyncio.to_thread(bench._create_summary_table, long_df),
        asyncio.to_thread(bench._create_per_task_table, long_df, pivot=pivot),
    )
    if summary.is_empty:
        return _empty_summary(bench.name, bench_schema, tasks_meta)
    summary_pl = summary.df

    per_task_rows, task_cols_out = _per_task_rows_and_cols(per_task_pl)

    trained_on_by_model = _trained_on_map_cached(bench.name)

    # (model_name, experiment_id) -> that experiment's kwargs, used for
    # SummaryRowSchema.experiments and to patch MODEL_REGISTRY below via
    # run_model_meta_to_schema. See _extract_variant_kwargs.
    variants_by_model = _extract_variant_kwargs(long_df)

    custom_group_cols_by_dim: dict[str, tuple[str, ...]] = summary.custom_group_cols
    all_custom_group_cols = {
        c for cols in custom_group_cols_by_dim.values() for c in cols
    }
    type_cols = [
        c
        for c in summary_pl.columns
        if c not in _SUMMARY_META_COLS and c not in all_custom_group_cols
    ]

    declared_by_dim: dict[str, CustomGrouping] = {
        a.name: a for a in bench.aggregations if isinstance(a, CustomGrouping)
    }

    language_filtered = bool(languages)
    task_to_type: dict[str, str] = (
        {tm.name: tm.type for tm in tasks_meta} if language_filtered else {}
    )

    # Off-thread: ``model_construct`` releases the GIL in pydantic-core.
    rows = await asyncio.to_thread(
        _build_summary_rows,
        summary_pl,
        summary,
        type_cols,
        per_task_rows,
        trained_on_by_model,
        task_to_type,
        language_filtered,
        variants_by_model=variants_by_model,
        custom_group_cols_by_dim=custom_group_cols_by_dim,
    )

    revisions = run_revisions(long_df)
    for row in rows:
        row.model_revision = revisions.get((row.model.name, row.experiment_id or ""))

    if any(is_modality_experiment(row.experiments) for row in rows):
        # The client can narrow tasks later. Keep the full task universe and do
        # not present a partial modality run as a complete benchmark aggregate.
        task_cols_out = list(bench_schema.tasks)
        for row in rows:
            if not is_modality_experiment(row.experiments):
                continue
            for field, selected in (
                ("mean_task", bench.tasks),
                ("mean_public", [t for t in bench.tasks if t.metadata.is_public]),
                ("mean_private", [t for t in bench.tasks if not t.metadata.is_public]),
            ):
                scores = [row.scores_by_task.get(t.metadata.name) for t in selected]
                if not scores or any(v is None for v in scores):
                    setattr(row, field, None)

    custom_groupings_out: list[CustomGroupingSchema] = []
    for dim, cols in custom_group_cols_by_dim.items():
        declared = declared_by_dim.get(dim)
        group_by_label = {g.label: g for g in declared.groups} if declared else {}
        labels = [c.removeprefix(f"{_CUSTOM_GROUP_COL_PREFIX}{dim}::") for c in cols]
        out_groups: list[CustomGroupSchema] = []
        for label in labels:
            declared_group = group_by_label.get(label)
            if declared_group is None:
                tasks_out: list[str] = []
                tasks_complete = True
            else:
                tasks_out = [
                    t.metadata.name
                    for t in declared_group.tasks
                    if _is_whole_task_ref(t)
                ]
                tasks_complete = all(
                    _is_whole_task_ref(t) for t in declared_group.tasks
                )
            out_groups.append(
                CustomGroupSchema(
                    label=label,
                    description=declared_group.description if declared_group else None,
                    tasks=tasks_out,
                    tasks_complete=tasks_complete,
                )
            )
        custom_groupings_out.append(CustomGroupingSchema(name=dim, groups=out_groups))

    return BenchmarkSummarySchema(
        benchmark_name=bench.name,
        task_types=type_cols,
        tasks=task_cols_out,
        tasks_meta=tasks_meta,
        rows=rows,
        aggregations=bench_schema.aggregations,
        custom_groupings=custom_groupings_out,
        show_zero_shot=bench_schema.show_zero_shot,
    )


def _build_summary_rows(  # noqa: PLR0914
    summary_pl: pl.DataFrame,
    summary: SummaryTable,
    type_cols: list[str],
    per_task_rows: dict[tuple[str, str], dict[str, float]],
    trained_on_by_model: dict[str, tuple[str, ...]],
    task_to_type: dict[str, str],
    language_filtered: bool,
    variants_by_model: dict[tuple[str, str], dict[str, Any]] | None = None,
    custom_group_cols_by_dim: dict[str, tuple[str, ...]] | None = None,
) -> list[SummaryRowSchema]:
    """Sync row-construction loop; off-loaded via ``asyncio.to_thread``."""
    custom_group_cols_by_dim = custom_group_cols_by_dim or {}
    rows: list[SummaryRowSchema] = []
    for idx, row in enumerate(summary_pl.iter_rows(named=True)):
        full = row["Model"]
        experiment_id = row.get("_experiment_id") or ""
        meta = MODEL_REGISTRY.get(full)
        if meta is None:
            logger.debug("Skipping %s — no MODEL_REGISTRY entry", full)
            continue

        zs_raw = row.get("Zero-shot")
        zs = int(zs_raw) if zs_raw is not None else None
        run_meta = (
            variants_by_model.get((full, experiment_id))
            if experiment_id and variants_by_model
            else None
        )
        model_schema = (
            run_model_meta_to_schema(meta, run_meta, zero_shot_pct=zs)
            if run_meta
            else model_meta_to_schema(meta, zero_shot_pct=zs)
        )

        rank_raw = row.get(summary.rank_col)
        rank = int(rank_raw) if rank_raw is not None else idx + 1
        mean_task = row.get(summary.primary_metric_col)
        mean_type = (
            row.get(summary.task_type_mean_col) if summary.task_type_mean_col else None
        )
        scores_by_task_type = {
            col: v for col in type_cols if (v := row[col]) is not None
        }
        scores_by_task = per_task_rows.get((full, experiment_id), {})

        scores_by_custom_group = {
            dim: {
                col.removeprefix(f"{_CUSTOM_GROUP_COL_PREFIX}{dim}::"): v
                for col in cols
                if (v := row[col]) is not None
            }
            for dim, cols in custom_group_cols_by_dim.items()
        }

        if language_filtered and scores_by_task:
            scores_by_task_type, mean_task, mean_type = _recompute_lenient_means(
                scores_by_task, task_to_type
            )

        bt_score, bt_score_low, bt_score_high = (row.get(c) for c in _BT_SCORE_COLS)

        rows.append(
            SummaryRowSchema.model_construct(
                rank=rank,
                model=model_schema,
                experiment_id=experiment_id or None,
                zero_shot_pct=model_schema.zero_shot_pct,
                active_params_b=model_schema.active_params_b,
                total_params_b=model_schema.total_params_b,
                embedding_dim=model_schema.embedding_dim,
                max_tokens=_format_max_tokens(model_schema.max_tokens),
                mean_task=mean_task,
                mean_task_type=mean_type,
                mean_public=(
                    row.get(summary.mean_public_col)
                    if summary.mean_public_col
                    else None
                ),
                mean_private=(
                    row.get(summary.mean_private_col)
                    if summary.mean_private_col
                    else None
                ),
                bt_score=bt_score,
                bt_score_low=bt_score_low,
                bt_score_high=bt_score_high,
                scores_by_task_type=scores_by_task_type,
                scores_by_task=scores_by_task,
                scores_by_custom_group=scores_by_custom_group,
                trained_on_tasks=list(trained_on_by_model.get(full, ())),
                experiments=variants_by_model.get((full, experiment_id))
                if variants_by_model
                else None,
            )
        )
    return rows


async def build_benchmark_per_language(
    name: str, tasks: tuple[str, ...] = ()
) -> BenchmarkPerLanguageSchema:
    """Per-(model, language) mean main_score for one benchmark."""
    from mteb.api.frames import _load_per_benchmark_frames

    bench = mteb.get_benchmark(name)
    frames, _ = _load_per_benchmark_frames()
    long_df = frames.get(bench.name)
    if (
        long_df is None
        or long_df.is_empty()
        or "model_name" not in long_df.columns
        or "language" not in long_df.columns
    ):
        return BenchmarkPerLanguageSchema(benchmark_name=bench.name, rows=[])

    if tasks:
        long_df = long_df.filter(pl.col("task_name").is_in(tasks))
    long_df = preserve_modality_revisions(long_df)

    # One to_thread span covers both the polars collect and the N×M Python accum.
    rows = await asyncio.to_thread(_build_per_language_rows, long_df, bench)

    return BenchmarkPerLanguageSchema(benchmark_name=bench.name, rows=rows)


def _extract_variant_kwargs(
    long_df: pl.DataFrame,
) -> dict[tuple[str, str], dict[str, Any]]:
    """``(model_name, experiment_id) -> that experiment's kwargs``, from ``long_df``.

    The key matches the experiment ID in the benchmark tables. The dict also carries that
    run's own model_type/embed_dim/output_dtypes (folded in by
    `_build_pre_agg_df`), used to patch MODEL_REGISTRY via
    `run_model_meta_to_schema`.
    """
    variants_by_model: dict[tuple[str, str], dict[str, Any]] = {}
    if "experiments" not in long_df.columns:
        return variants_by_model

    columns = ["model_name", "experiments"]
    if _EXPERIMENT_ID_COL in long_df.columns:
        columns.append(_EXPERIMENT_ID_COL)

    variant_pl = (
        long_df.lazy()
        .filter(pl.col("experiments").is_not_null())
        .select(columns)
        .unique()
        .collect()
    )
    for vr in _ensure_experiment_id(variant_pl).iter_rows(named=True):
        exp = vr["experiments"]
        if not exp:
            continue
        clean = {k: v for k, v in dict(exp).items() if _has_meaningful_value(v)}
        if not clean:
            continue
        vid = vr[_EXPERIMENT_ID_COL]
        if not vid:
            continue
        variants_by_model[(vr["model_name"], vid)] = clean
    return variants_by_model


def _build_per_language_rows(
    long_df: pl.DataFrame,
    benchmark: Benchmark | None = None,
) -> list[BenchmarkPerLanguageRowSchema]:
    """Sync groupby + row accumulation; off-loaded via ``asyncio.to_thread``."""
    from mteb.benchmarks._create_table import (
        _EXPERIMENT_ID_COL,
        _ensure_experiment_id,
        _incomplete_task_pairs,
        _null_incomplete_scores,
    )

    # One row per (model, experiment variant), matching Summary/Per-task.
    long_df = _ensure_experiment_id(long_df)
    variants_by_model = _extract_variant_kwargs(long_df)

    revisions = run_revisions(long_df)
    modality_keys = [
        key
        for key, params in variants_by_model.items()
        if is_modality_experiment(params)
    ]
    modality_frame = None
    if benchmark is not None and modality_keys:
        keys = pl.DataFrame(
            modality_keys,
            schema=["model_name", _EXPERIMENT_ID_COL],
            orient="row",
        )
        modality_frame = long_df.join(
            keys, on=["model_name", _EXPERIMENT_ID_COL], how="semi"
        )

    # Null partially-covered (model, variant, task) scores before averaging
    # — same rule _create_table.py applies elsewhere (issue #5101).
    long_df = _null_incomplete_scores(
        long_df,
        _incomplete_task_pairs(long_df),
        keys=("model_name", _EXPERIMENT_ID_COL, "task_name"),
    )
    if benchmark is not None and modality_frame is not None:
        # A missing French translation must not erase a valid English score.
        # Validate each modality run against the subsets for that language;
        # retain the existing completeness rule for historical results.
        parts = [long_df.join(keys, on=["model_name", _EXPERIMENT_ID_COL], how="anti")]
        for group in modality_frame.explode("language").partition_by("language"):
            language = group["language"][0]
            if language is None:
                continue
            validated = validate_modality_coverage(group, benchmark, (language,))
            parts.append(validated.with_columns(pl.concat_list("language")))
        long_df = pl.concat(parts)
    grouped = (
        long_df.lazy()
        .explode("language")
        # Average within each task first, so tasks with more splits or subsets
        # don't weigh more in a language's score.
        .group_by(["model_name", _EXPERIMENT_ID_COL, "language", "task_name"])
        .agg(pl.col("score").mean())
        .group_by(["model_name", _EXPERIMENT_ID_COL, "language"])
        .agg(pl.col("score").mean())
        .collect(engine="streaming")
    )
    model_names = grouped["model_name"].to_list()
    experiment_ids = grouped[_EXPERIMENT_ID_COL].to_list()
    codes = grouped["language"].to_list()
    scores = grouped["score"].to_list()
    rows: dict[tuple[str, str], dict[str, float]] = {}
    for mn, eid, code, score in zip(
        model_names, experiment_ids, codes, scores, strict=True
    ):
        if not mn or code is None or score is None:
            continue
        rows.setdefault((mn, eid or ""), {})[language_label(code)] = score
    return [
        BenchmarkPerLanguageRowSchema.model_construct(
            model_name=mn,
            experiment_id=eid or None,
            model_revision=revisions.get((mn, eid)),
            scores_by_language=s,
            experiments=variants_by_model.get((mn, eid)) if eid else None,
        )
        for (mn, eid), s in rows.items()
    ]


@functools.cache
def _task_to_hosting_benchmarks() -> dict[str, list[str]]:
    """Reverse index: task name -> list of benchmarks that include it."""
    out: dict[str, list[str]] = {}
    for bench in mteb.get_benchmarks():
        for t in bench.tasks:
            out.setdefault(t.metadata.name, []).append(bench.name)
    return out


def build_task_scores(  # noqa: PLR0914
    name: str, all_df: pl.DataFrame | None = None
) -> TaskScoresSchema:
    """Per-model scores for a single task across every benchmark hosting it.

    ``subset_scores`` is nested ``{subset: {split: score}}`` so the UI can pivot
    either way. The rolled-up ``score`` means across subsets (using the mean
    across splits per subset), but only when the model covers every (subset, split)
    in the task metadata; ``null`` otherwise so partial-coverage models can't
    outrank full-coverage peers.
    """
    cls = _TASKS_REGISTRY[name]
    task_meta = task_to_meta_schema(cls)

    hosting_benchmarks = list(_task_to_hosting_benchmarks().get(name, ()))

    if all_df is None:
        from mteb.api.frames import _load_per_benchmark_frames

        # Use the all-results frame so multilingual tasks aren't trimmed to one
        # benchmark's locale selection.
        _, all_df = _load_per_benchmark_frames()
    task_frame = all_df.filter(pl.col("task_name") == name)
    eval_splits = list(cls.metadata.eval_splits)
    if eval_splits:
        task_frame = task_frame.filter(pl.col("split").is_in(eval_splits))
    hf_subsets = list(cls.metadata.hf_subsets)
    if hf_subsets:
        task_frame = task_frame.filter(pl.col("subset").is_in(hf_subsets))

    # (model, experiment) -> subset -> split -> score
    seen: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    all_subsets: set[str] = set()
    all_splits: set[str] = set()
    if not task_frame.is_empty():
        # Each score belongs to a single run, task, split, and subset.
        deduped = _ensure_experiment_id(task_frame).drop_nulls("score")
        all_subsets = set(deduped["subset"].unique().to_list())
        all_splits = set(deduped["split"].unique().to_list())
        for mn, eid, subset, split, cell_score in deduped.select(
            "model_name", _EXPERIMENT_ID_COL, "subset", "split", "score"
        ).iter_rows():
            seen.setdefault((mn, eid), {}).setdefault(subset, {})[split] = cell_score

    variants = _extract_variant_kwargs(task_frame)
    rows: list[TaskScoreRowSchema] = []
    for model_name, eid in sorted(seen):
        subset_scores = seen[model_name, eid]
        meta = MODEL_REGISTRY.get(model_name)
        if meta is None:
            continue
        score: float | None

        # Coverage comes from the metadata: a split or subset that no model has
        # run is still required.
        fully_covered = all(
            subset in subset_scores
            and set(eval_splits or all_splits).issubset(subset_scores[subset])
            for subset in (hf_subsets or all_subsets)
        )
        if fully_covered:
            score = sum(
                sum(splits.values()) / len(splits) for splits in subset_scores.values()
            ) / len(subset_scores)
        else:
            score = None

        trained_on: bool | None
        if meta.training_datasets:
            trained_on = name in meta.training_datasets
        else:
            trained_on = None
        run_meta = variants.get((model_name, eid)) if eid else None
        rows.append(
            TaskScoreRowSchema.model_construct(
                rank=0,
                model=(
                    run_model_meta_to_schema(meta, run_meta)
                    if run_meta
                    else model_meta_to_schema(meta)
                ),
                score=score,
                subset_scores=subset_scores,
                experiments=run_meta,
                benchmarks=list(hosting_benchmarks),
                trained_on=trained_on,
            )
        )

    rows.sort(
        key=lambda r: (
            r.score is None,
            -(r.score if r.score is not None else 0.0),
            r.model.name,
        )
    )
    for i, row in enumerate(rows, start=1):
        row.rank = i

    return TaskScoresSchema(
        task=task_meta,
        benchmarks=hosting_benchmarks,
        subsets=sorted(all_subsets),
        splits=sorted(all_splits),
        rows=rows,
    )


# Tracks ``_summary_schemas``; must evict in lockstep if that ever gains a cap.
_summary_row_indices: dict[str, dict[str, list[SummaryRowSchema]]] = {}


def _summary_row_index(
    bench_name: str, summary: BenchmarkSummarySchema
) -> dict[str, list[SummaryRowSchema]]:
    """Cached ``{model_name -> runs}`` for O(1) lookups in ``build_model_scores``."""
    cached = _summary_row_indices.get(bench_name)
    if cached is None:
        cached = {}
        for row in summary.rows:
            cached.setdefault(row.model.name, []).append(row)
        _summary_row_indices[bench_name] = cached
    return cached


async def build_model_scores(name: str) -> ModelScoresSchema:
    """Per-benchmark scores for a single model.

    Iterates every registered benchmark — including off-menu ones — so
    submissions to hidden benchmarks still surface on the model detail page.
    """
    from mteb.api.cache import get_summary

    all_benchmarks = mteb.get_benchmarks()
    results = await asyncio.gather(
        *(get_summary(b.name) for b in all_benchmarks),
        return_exceptions=True,
    )
    return _model_scores_from_summaries(name, zip(all_benchmarks, results, strict=True))


def _model_scores_from_summaries(
    name: str,
    bench_summaries: Iterable[tuple[Benchmark, BenchmarkSummarySchema | BaseException]],
) -> ModelScoresSchema:
    meta = MODEL_REGISTRY[name]
    default_meta = None
    rows: list[ModelScoreRowSchema] = []

    for bench, summary in bench_summaries:
        if isinstance(summary, BaseException):
            continue
        for row in _summary_row_index(bench.name, summary).get(name, []):
            if default_meta is None and not row.experiments:
                default_meta = row.model
            rows.append(
                ModelScoreRowSchema.model_construct(
                    experiments=row.experiments,
                    benchmark_name=bench.name,
                    benchmark_display_name=bench.display_name or bench.name,
                    rank=row.rank,
                    total_models=len(summary.rows),
                    mean_task=row.mean_task,
                    mean_task_type=row.mean_task_type,
                    zero_shot_pct=row.zero_shot_pct,
                    task_types=summary.task_types,
                    scores_by_task_type=row.scores_by_task_type,
                )
            )
    rows.sort(key=lambda r: r.rank)
    return ModelScoresSchema(
        model=default_meta or model_meta_to_schema(meta), rows=rows
    )


Bucket = tuple[float, float | None]


def _pick_leader(
    rows: list[SummaryRowSchema], lo_b: float, hi_b: float | None
) -> SummaryRowSchema | None:
    """Lowest-rank row inside ``[lo_b, hi_b)`` (billions); ``hi`` exclusive so buckets stitch."""
    best: SummaryRowSchema | None = None
    best_rank: int | None = None
    for r in rows:
        if r.total_params_b is None or r.total_params_b <= 0 or r.total_params_b < lo_b:
            continue
        if hi_b is not None and r.total_params_b >= hi_b:
            continue
        if best_rank is None or r.rank < best_rank:
            best_rank = r.rank
            best = r
    return best


async def build_benchmark_leaders(
    name: str, buckets: list[Bucket]
) -> BenchmarkLeadersSchema:
    """Per-size-bucket leaders, reusing the cached summary."""
    from mteb.api.cache import get_summary

    summary = await get_summary(name)
    out_buckets: list[BucketLeaderSchema] = []
    for lo_m, hi_m in buckets:
        lo_b = lo_m / 1000.0
        hi_b = hi_m / 1000.0 if hi_m is not None else None
        row = _pick_leader(summary.rows, lo_b, hi_b)
        leader: LeaderRowSchema | None = None
        if row is not None:
            score = row.mean_task if row.mean_task is not None else row.mean_task_type
            leader = LeaderRowSchema.model_construct(
                rank=row.rank,
                model=LeaderModelSchema.model_construct(
                    name=row.model.name,
                    experiments=row.experiments,
                    model_type=row.model.model_type,
                ),
                mean_task=score,
                total_params_b=row.total_params_b,
            )
        out_buckets.append(
            BucketLeaderSchema.model_construct(min=lo_m, max=hi_m, leader=leader)
        )
    return BenchmarkLeadersSchema(benchmark_name=name, buckets=out_buckets)
