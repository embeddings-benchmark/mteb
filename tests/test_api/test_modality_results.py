"""Modality experiment identity and coverage through cache, Parquet, and API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic_settings")

import mteb
from mteb.api import adapters, aggregators, frames
from mteb.api.modality_results import (
    export_modality_results,
    preserve_modality_revisions,
    validate_modality_coverage,
)
from mteb.benchmarks.benchmark import Benchmark, BenchmarkAggregation
from mteb.results import TaskResult

MODEL = "mteb/baseline-random-encoder"
HR = "Vidore3HrRetrieval.v2"
FINANCE = "Vidore3FinanceEnRetrieval.v2"
LANGS = {"english": "eng-Latn", "french": "fra-Latn"}


def _save_run(cache, mode, revision, scores, *, task=HR, experiment=None):
    meta = mteb.get_model_meta(MODEL).model_copy(
        update={
            "revision": revision,
            "experiment_kwargs": {"corpus_modalities": mode} if mode else experiment,
        }
    )
    result = TaskResult(
        task_name=task,
        dataset_revision="synthetic-test-revision",
        mteb_version="2.27.0",
        evaluation_time=1.0,
        scores={
            "test": [
                {"hf_subset": subset, "languages": [LANGS[subset]], "main_score": score}
                for subset, score in scores.items()
            ]
        },
    )
    cache.save_to_cache(result, meta)


def _export(cache, path):
    results = cache.load_results(include_remote=False, load_experiments="match_name")
    results._to_dataset(include_model_revision=True).to_parquet(path)
    return pl.read_parquet(path)


@pytest.fixture
def api_frames(monkeypatch):
    bench = Benchmark(
        name="modality-api-test",
        tasks=[
            mteb.get_task(name, hf_subsets=["english", "french"])
            for name in (HR, FINANCE)
        ],
        aggregations=(
            BenchmarkAggregation.MEAN_TASK,
            BenchmarkAggregation.PUBLIC_PRIVATE,
        ),
    )
    monkeypatch.setattr(mteb, "get_benchmark", lambda name: bench)

    def install(frame):
        monkeypatch.setattr(
            frames, "_load_per_benchmark_frames", lambda: ({bench.name: frame}, frame)
        )
        aggregators._benchmark_language_codes.cache_clear()
        aggregators._trained_on_map_cached.cache_clear()
        adapters._benchmark_schema_cache.clear()
        return bench

    yield install
    aggregators._benchmark_language_codes.cache_clear()
    aggregators._trained_on_map_cached.cache_clear()
    adapters._benchmark_schema_cache.clear()


def test_experiment_cache_parquet_summary_round_trip(tmp_path: Path, api_frames):
    cache = mteb.ResultCache(tmp_path / "cache")
    for mode, score in [(["text"], 0.2), (["image"], 0.4), (["image", "text"], 0.6)]:
        _save_run(cache, mode, "rev-a", {"english": score, "french": score})
    # A second revision must remain a separate candidate, not averaged into rev-a.
    _save_run(cache, ["text"], "rev-b", {"english": 0.8, "french": 0.8})
    frame = _export(cache, tmp_path / "results.parquet")
    assert frame.height == 8
    bench = api_frames(frame)
    summary = asyncio.run(aggregators.build_benchmark_summary(bench.name, cache))
    assert len(summary.rows) == 4
    assert {r.model_revision for r in summary.rows} == {"rev-a", "rev-b"}
    assert len({r.experiment_id for r in summary.rows}) == 4
    assert sorted(r.scores_by_task[HR] for r in summary.rows) == [0.2, 0.4, 0.6, 0.8]
    assert all(r.mean_task is None for r in summary.rows)  # missing Finance
    assert set(summary.tasks) == {HR, FINANCE}
    expected_kwargs = frame["experiments"].to_list()
    assert all(r.experiments in expected_kwargs for r in summary.rows)
    per_language = asyncio.run(
        aggregators.build_benchmark_per_language(bench.name, (HR,))
    )
    assert {r.experiment_id for r in per_language.rows} == {
        r.experiment_id for r in summary.rows
    }
    assert {r.model_revision for r in per_language.rows} == {"rev-a", "rev-b"}


def test_missing_queries_cannot_be_stitched_across_revisions(
    tmp_path: Path, api_frames
):
    cache = mteb.ResultCache(tmp_path / "cache")
    _save_run(cache, ["text"], "rev-a", {"english": 0.2})
    _save_run(cache, ["text"], "rev-b", {"french": 0.8})
    frame = _export(cache, tmp_path / "results.parquet")
    bench = api_frames(frame)
    summary = asyncio.run(aggregators.build_benchmark_summary(bench.name, cache))
    assert summary.rows == []
    english = asyncio.run(
        aggregators.build_benchmark_summary(bench.name, cache, ("English",))
    )
    assert len(english.rows) == 1
    assert english.rows[0].model_revision == "rev-a"
    assert english.rows[0].scores_by_task == {HR: 0.2}
    assert english.rows[0].mean_task is None


def test_declared_coverage_does_not_depend_on_other_submissions(
    tmp_path: Path, api_frames
):
    cache = mteb.ResultCache(tmp_path / "cache")
    _save_run(cache, ["text"], "rev-a", {"english": 0.3})
    frame = _export(cache, tmp_path / "results.parquet")
    bench = api_frames(frame)
    assert validate_modality_coverage(frame, bench, ())["score"].to_list() == [None]
    assert validate_modality_coverage(frame, bench, ("English",))[
        "score"
    ].to_list() == [0.3]
    invalid = frame.with_columns(pl.lit(float("nan")).alias("score"))
    assert validate_modality_coverage(invalid, bench, ("English",))[
        "score"
    ].to_list() == [None]


def test_legacy_experiments_and_missing_revision_stay_compatible(
    tmp_path: Path, api_frames
):
    cache = mteb.ResultCache(tmp_path / "cache")
    _save_run(cache, None, "rev-a", {"english": 0.3}, experiment={"batch_size": 4})
    frame = _export(cache, tmp_path / "results.parquet")
    bench = api_frames(frame)
    assert preserve_modality_revisions(frame).equals(frame)
    assert validate_modality_coverage(frame, bench, ())["score"].to_list() == [0.3]
    assert preserve_modality_revisions(frame.drop("model_revision")).equals(
        frame.drop("model_revision")
    )


def test_per_language_task_scope_and_cache_keys(tmp_path: Path, api_frames):
    from mteb.api import cache as api_cache

    cache = mteb.ResultCache(tmp_path / "cache")
    _save_run(cache, ["text"], "rev-a", {"english": 0.2, "french": 0.2})
    _save_run(cache, ["text"], "rev-a", {"english": 0.8, "french": 0.8}, task=FINANCE)
    frame = _export(cache, tmp_path / "results.parquet")
    bench = api_frames(frame)
    full = asyncio.run(aggregators.build_benchmark_summary(bench.name, cache))
    assert full.rows[0].mean_task == pytest.approx(0.5)
    all_tasks = asyncio.run(aggregators.build_benchmark_per_language(bench.name))
    hr = asyncio.run(aggregators.build_benchmark_per_language(bench.name, (HR,)))
    assert all_tasks.rows[0].scores_by_language["English"] == pytest.approx(0.5)
    assert hr.rows[0].scores_by_language["English"] == pytest.approx(0.2)
    assert hr.rows[0].experiment_id == full.rows[0].experiment_id
    api_cache._per_language_bytes.store.clear()

    async def cached():
        a = await api_cache.get_per_language_bytes(bench.name)
        b = await api_cache.get_per_language_bytes(bench.name, (HR,))
        assert a != b
        assert b is await api_cache.get_per_language_bytes(bench.name, (HR,))

    asyncio.run(cached())
    api_cache._per_language_bytes.store.clear()


def test_fallback_export_keeps_modality_revisions_and_legacy_behavior(tmp_path):
    from mteb.results import BenchmarkResults

    cache = mteb.ResultCache(tmp_path)
    for revision, score in [("rev-a", 0.2), ("rev-b", 0.8)]:
        _save_run(cache, ["text"], revision, {"english": score})
        _save_run(cache, None, revision, {"english": score})
    results = cache.load_results(include_remote=False, load_experiments="match_name")
    legacy = BenchmarkResults(
        model_results=[
            r for r in results.model_results if not r.model_meta.experiment_kwargs
        ]
    )
    exported = export_modality_results(results)
    modes = exported.filter(
        pl.col("experiments").struct.field("corpus_modalities").is_not_null()
    )
    assert modes.height == 2
    assert set(modes["model_revision"]) == {"rev-a", "rev-b"}
    old = exported.filter(pl.col("experiments").is_null())
    expected = legacy._to_results_df()
    assert old.select("model_revision", "score").equals(
        expected.select("model_revision", "score")
    )


def test_per_language_route_validates_and_normalizes_task_scope(
    tmp_path, api_frames, monkeypatch
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mteb.api import routes
    from mteb.api.schemas import BenchmarkPerLanguageSchema
    from mteb.api.serialization import serialize_schema

    cache = mteb.ResultCache(tmp_path / "cache")
    _save_run(cache, ["text"], "rev-a", {"english": 0.2})
    bench = api_frames(_export(cache, tmp_path / "results.parquet"))
    monkeypatch.setattr(routes, "_require_benchmark", lambda name: None)
    seen = []

    async def get_bytes(name, tasks=()):
        seen.append(tasks)
        return serialize_schema(
            BenchmarkPerLanguageSchema(benchmark_name=name, rows=[])
        )

    monkeypatch.setattr(routes, "get_per_language_bytes", get_bytes)
    app = FastAPI()
    app.include_router(routes.router, prefix="/v1")
    with TestClient(app) as client:
        endpoint = f"/v1/benchmarks/{bench.name}/per-language"
        assert (
            client.get(
                endpoint, params=[("tasks", HR + "," + FINANCE), ("tasks", HR)]
            ).status_code
            == 200
        )
        assert seen == [tuple(sorted([HR, FINANCE]))]
        assert (
            client.get(endpoint, params={"tasks": "not-in-benchmark"}).status_code
            == 422
        )
        assert len(seen) == 1


def test_per_language_retains_available_modality_languages(tmp_path, api_frames):
    cache = mteb.ResultCache(tmp_path / "cache")
    _save_run(cache, None, "rev-a", {"english": 0.5, "french": 0.6})
    _save_run(cache, ["text"], "rev-a", {"english": 0.3})
    _save_run(cache, ["image"], "rev-a", {"french": 0.4})
    bench = api_frames(_export(cache, tmp_path / "results.parquet"))
    per_language = asyncio.run(
        aggregators.build_benchmark_per_language(bench.name, (HR,))
    )
    assert len(per_language.rows) == 3
    by_mode = {
        tuple((row.experiments or {}).get("corpus_modalities", [])): row
        for row in per_language.rows
    }
    assert by_mode[()].scores_by_language == {"English": 0.5, "French": 0.6}
    assert by_mode[("text",)].scores_by_language == {"English": 0.3}
    assert by_mode[("image",)].scores_by_language == {"French": 0.4}
    for language, mode in [("English", "text"), ("French", "image")]:
        summary = asyncio.run(
            aggregators.build_benchmark_summary(bench.name, cache, (language,))
        )
        matching = next(row for row in summary.rows if row.experiments)
        assert matching.experiment_id == by_mode[(mode,)].experiment_id
        assert (
            matching.scores_by_task[HR] == by_mode[(mode,)].scores_by_language[language]
        )
