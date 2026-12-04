"""Coverage and run identity for explicitly configured modality experiments."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any, cast

import polars as pl

from mteb.benchmarks._create_table import _EXPERIMENT_ID_COL, _ensure_experiment_id
from mteb.languages import language_label

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mteb.benchmarks.benchmark import Benchmark
    from mteb.results import BenchmarkResults, ModelResult


def is_modality_experiment(params: Mapping[str, Any] | None) -> bool:
    """Recognize recorded input selections; never infer them from capabilities."""
    return bool(
        params and (params.get("corpus_modalities") or params.get("query_modalities"))
    )


def _has_modality_experiments(frame: pl.DataFrame) -> bool:
    dtype = frame.schema.get("experiments")
    if frame.is_empty() or not isinstance(dtype, pl.Struct):
        return False
    fields = {field.name for field in dtype.fields}
    return any(
        frame["experiments"].struct.field(name).is_not_null().any()
        for name in fields & {"corpus_modalities", "query_modalities"}
    )


def preserve_modality_revisions(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep modality runs distinct without adding synthetic model kwargs.

    Preserve existing named experiment IDs. The API returns the resulting opaque
    ID to clients, so summary and per-language rows can be joined unambiguously.
    """
    if not _has_modality_experiments(frame):
        return frame
    keyed = _ensure_experiment_id(frame)
    if "model_revision" not in keyed.columns:
        return keyed
    ids = [
        json.dumps(
            [row[_EXPERIMENT_ID_COL], row["model_revision"]], separators=(",", ":")
        )
        if is_modality_experiment(row["experiments"])
        else row[_EXPERIMENT_ID_COL]
        for row in keyed.select(
            _EXPERIMENT_ID_COL, "model_revision", "experiments"
        ).iter_rows(named=True)
    ]
    return keyed.with_columns(pl.Series(_EXPERIMENT_ID_COL, ids, dtype=pl.String))


def run_revisions(frame: pl.DataFrame) -> dict[tuple[str, str], str | None]:
    """Revision for a modality run; legacy merged revisions remain unspecified."""
    if "model_revision" not in frame.columns or not _has_modality_experiments(frame):
        return {}
    return {
        (row["model_name"], row[_EXPERIMENT_ID_COL]): row["model_revision"]
        for row in _ensure_experiment_id(frame)
        .select("model_name", _EXPERIMENT_ID_COL, "model_revision", "experiments")
        .unique()
        .iter_rows(named=True)
        if is_modality_experiment(row["experiments"])
    }


def validate_modality_coverage(
    frame: pl.DataFrame, benchmark: Benchmark, languages: tuple[str, ...]
) -> pl.DataFrame:
    """Null a task score if the experiment lacks declared split/subset coverage.

    Observed rows alone cannot establish completeness: every submitted experiment
    might contain only English. Use task definitions, narrowed by requested query
    languages, and leave historical runs without modality metadata unchanged.
    """
    if not _has_modality_experiments(frame):
        return frame
    expected: dict[str, set[tuple[str, str]]] = {}
    for task in benchmark.tasks:
        eval_langs = task.metadata.eval_langs
        subsets = [
            subset
            for subset in task.hf_subsets
            if not languages
            or any(
                code in languages or language_label(code) in languages
                for code in (
                    eval_langs[subset] if isinstance(eval_langs, dict) else eval_langs
                )
            )
        ]
        expected[task.metadata.name] = {
            (split, subset) for split in task.eval_splits for subset in subsets
        }
    keyed = _ensure_experiment_id(frame)
    identity = ["model_name", _EXPERIMENT_ID_COL, "task_name"]
    if "model_revision" in keyed.columns:
        identity.append("model_revision")
    validated = []
    for group in keyed.partition_by(identity, maintain_order=True):
        if not is_modality_experiment(group["experiments"][0]):
            validated.append(group)
            continue
        present = {
            (row["split"], row["subset"])
            for row in group.select("split", "subset", "score").iter_rows(named=True)
            if row["score"] is not None and math.isfinite(row["score"])
        }
        if not expected.get(group["task_name"][0], set()) <= present:
            validated.append(
                group.with_columns(pl.lit(None, dtype=pl.Float64).alias("score"))
            )
        else:
            validated.append(group)
    return pl.concat(validated)


def export_modality_results(results: BenchmarkResults) -> pl.DataFrame:
    """Preserve modality revisions in fallback exports, retaining legacy joining."""
    from mteb.results import BenchmarkResults

    modality_runs: list[ModelResult] = []
    legacy_runs: list[ModelResult] = []
    for run in results.model_results:
        params = run.model_meta.experiment_kwargs if run.model_meta else None
        (modality_runs if is_modality_experiment(params) else legacy_runs).append(run)
    if not modality_runs:
        return results._to_results_df()
    # Export both populations together so an all-null legacy experiments column
    # cannot coerce the modality struct to a string during frame concatenation.
    joined_legacy = BenchmarkResults(model_results=legacy_runs).join_revisions()
    return cast(
        "pl.DataFrame",
        BenchmarkResults(model_results=[*modality_runs, *joined_legacy.model_results])
        ._to_dataset(include_model_revision=True)
        .to_polars(),
    )
