"""Offline unit and integration tests for MTEB cache integrity auditing and run diff diagnostics."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest

import mteb
from mteb.cache import (
    AuditIssueKind,
    AuditSeverity,
    DiffStatus,
    ResultCache,
    audit_cache,
    diff_results,
)
from mteb.get_tasks import _TASKS_REGISTRY
from mteb.models import ModelMeta
from mteb.results import ModelResult, TaskResult

_HISTORIC_RESULTS_DIR = Path(__file__).resolve().parent / "historic_results"


def _make_task_result(
    task_name: str,
    scores: dict[str, list[dict[str, object]]],
    *,
    dataset_revision: str = "rev-1",
    mteb_version: str | None = "2.27.33",
) -> TaskResult:
    return TaskResult(
        dataset_revision=dataset_revision,
        task_name=task_name,
        mteb_version=mteb_version,
        evaluation_time=1.25,
        scores=scores,  # type: ignore[arg-type]
    )


def _make_meta(
    name: str = "org/mock-model",
    revision: str = "rev1",
    experiment_kwargs: dict[str, object] | None = None,
) -> ModelMeta:
    overwrites: dict[str, object] = {"name": name, "revision": revision}
    if experiment_kwargs is not None:
        overwrites["experiment_kwargs"] = experiment_kwargs
    return ModelMeta.create_empty(overwrites=overwrites)


@pytest.mark.core
def test_diagnostics_module_has_no_heavy_top_level_imports() -> None:
    """mteb/cache/diagnostics.py must remain compatible with mteb-core (no torch/transformers/datasets)."""
    path = Path(__file__).resolve().parent.parent / "mteb" / "cache" / "diagnostics.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top_level_pkgs: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            top_level_pkgs.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_level_pkgs.add(alias.name.split(".")[0])
    banned = {
        "torch",
        "transformers",
        "sentence_transformers",
        "datasets",
        "scipy",
        "pandas",
    }
    assert top_level_pkgs.isdisjoint(banned), (
        f"Unexpected heavy top-level imports: {top_level_pkgs & banned}"
    )


@pytest.mark.core
def test_audit_empty_and_healthy_cache(tmp_path: Path) -> None:
    cache = ResultCache(cache_path=tmp_path)
    empty_report = cache.audit()
    assert empty_report.files_scanned == 0
    assert empty_report.is_healthy is True
    assert "(EMPTY)" in empty_report.to_markdown()

    meta = _make_meta("org/mock model (v1)", "rev1")
    sts_meta = _TASKS_REGISTRY["STS12"].metadata
    tr = _make_task_result(
        "STS12",
        {
            split: [
                {
                    "main_score": 0.72,
                    "hf_subset": subset,
                    "languages": sts_meta.hf_subsets_to_langscripts[subset],
                }
                for subset in sts_meta.hf_subsets
            ]
            for split in sts_meta.eval_splits
        },
        dataset_revision=sts_meta.revision,
    )
    cache.save_to_cache(tr, meta, encode_kwargs={"batch_size": 32})

    report = cache.audit()
    assert report.is_healthy is True
    assert report.files_scanned == 1
    assert report.valid_files == 1
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.info_count == 0
    assert report.counts_by_kind() == {}
    assert "(HEALTHY)" in report.to_markdown()
    assert report.to_dataframe().empty
    assert report.to_dict()["files_scanned"] == 1


@pytest.mark.core
def test_audit_aggregate_vs_non_aggregate_default_subset(tmp_path: Path) -> None:
    """Regular multi-subset tasks with only 'default' must flag INCOMPLETE_COVERAGE; AbsTaskAggregate must not."""
    cache = ResultCache(cache_path=tmp_path)
    meta = _make_meta("org/model", "rev1")

    # Regular multi-subset task (BelebeleRetrieval) storing only "default" -> MUST flag INCOMPLETE_COVERAGE
    belebele_meta = _TASKS_REGISTRY["BelebeleRetrieval"].metadata
    bad_regular = _make_task_result(
        "BelebeleRetrieval",
        {
            belebele_meta.eval_splits[0]: [
                {
                    "main_score": 0.5,
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                }
            ]
        },
        dataset_revision=belebele_meta.revision,
    )
    cache.save_to_cache(bad_regular, meta)

    # Real AbsTaskAggregate (CQADupstackRetrieval) storing "default" -> MUST NOT flag INCOMPLETE_COVERAGE
    cqa_meta = _TASKS_REGISTRY["CQADupstackRetrieval"].metadata
    good_agg = _make_task_result(
        "CQADupstackRetrieval",
        {
            split: [
                {
                    "main_score": 0.42,
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                }
            ]
            for split in cqa_meta.eval_splits
        },
        dataset_revision=cqa_meta.revision,
    )
    cache.save_to_cache(good_agg, meta)

    report = cache.audit()
    coverage_tasks = {
        i.task_name
        for i in report.filter_issues(kind=AuditIssueKind.INCOMPLETE_COVERAGE)
    }
    assert "BelebeleRetrieval" in coverage_tasks
    assert "CQADupstackRetrieval" not in coverage_tasks


@pytest.mark.core
@pytest.mark.parametrize(
    "fixture_name",
    ["Banking77Classification.json", "AJGT.json"],
)
def test_audit_loads_historic_pre_1_11_results(
    tmp_path: Path, fixture_name: str
) -> None:
    """Historic pre-v1.11 JSON files loadable by TaskResult.from_disk must not fail with INVALID_SCHEMA."""
    src = _HISTORIC_RESULTS_DIR / fixture_name
    assert src.exists()
    cache = ResultCache(cache_path=tmp_path)
    meta = _make_meta("org/historic-model", "rev1")
    rev_dir = tmp_path / "results" / meta.model_name_as_path() / "rev1"
    rev_dir.mkdir(parents=True)
    (rev_dir / "model_meta.json").write_text(
        json.dumps(meta.to_dict(), default=str), encoding="utf-8"
    )
    shutil.copy2(src, rev_dir / fixture_name)

    report = cache.audit(check_registry=False)
    assert report.files_scanned == 1
    assert report.valid_files == 1
    assert not report.filter_issues(kind=AuditIssueKind.INVALID_SCHEMA)
    assert report.is_healthy is True


@pytest.mark.core
def test_audit_detects_all_issue_kinds_and_isolates_faults(tmp_path: Path) -> None:
    cache = ResultCache(cache_path=tmp_path)
    sts_meta = _TASKS_REGISTRY["STS12"].metadata
    belebele_meta = _TASKS_REGISTRY["BelebeleRetrieval"].metadata

    # 1. Valid file with revision drift + mixed mteb_version range
    meta = _make_meta("org/model-a", "rev1")
    drifted = _make_task_result(
        "STS12",
        {
            split: [
                {
                    "main_score": 0.68,
                    "hf_subset": subset,
                    "languages": sts_meta.hf_subsets_to_langscripts[subset],
                }
                for subset in sts_meta.hf_subsets
            ]
            for split in sts_meta.eval_splits
        },
        dataset_revision="stale-revision-000",
        mteb_version="2.10.0-2.27.33",
    )
    cache.save_to_cache(drifted, meta)

    # 2. Incomplete coverage (only 1 subset of BelebeleRetrieval)
    first_subset = belebele_meta.hf_subsets[0]
    incomplete = _make_task_result(
        "BelebeleRetrieval",
        {
            belebele_meta.eval_splits[0]: [
                {
                    "main_score": 0.41,
                    "hf_subset": first_subset,
                    "languages": belebele_meta.hf_subsets_to_langscripts[first_subset],
                }
            ]
        },
        dataset_revision=belebele_meta.revision,
    )
    cache.save_to_cache(incomplete, meta)

    rev_dir = tmp_path / "results" / "org__model-a" / "rev1"

    # 3. Corrupt JSON file
    (rev_dir / "CorruptTask.json").write_text("{not valid json", encoding="utf-8")

    # 4. Non-object JSON file
    (rev_dir / "ListRootTask.json").write_text("[1, 2, 3]", encoding="utf-8")

    # 5. Schema-invalid JSON file
    (rev_dir / "BadSchemaTask.json").write_text(
        json.dumps({"task_name": "BadSchemaTask", "scores": {}}),
        encoding="utf-8",
    )

    # 6. Non-finite (NaN) score file
    nan_payload = {
        "dataset_revision": "rev-1",
        "task_name": "NanTask",
        "mteb_version": "2.27.33",
        "evaluation_time": 1.0,
        "scores": {
            "test": [
                {
                    "main_score": float("nan"),
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                }
            ]
        },
    }
    (rev_dir / "NanTask.json").write_text(
        json.dumps(nan_payload, allow_nan=True), encoding="utf-8"
    )

    # 7. Malformed line in run_settings.jsonl
    with (rev_dir / "run_settings.jsonl").open("a", encoding="utf-8") as f:
        f.write("{broken jsonl line\n")

    # 8. Plain revision folder without model_meta.json -> WARNING
    no_meta_dir = tmp_path / "results" / "org__model-b" / "rev1"
    no_meta_dir.mkdir(parents=True)
    drifted.to_disk(no_meta_dir / "STS12.json")

    # 9. Experiment folder without model_meta.json -> ERROR
    exp_dir = tmp_path / "results" / "org__model-a" / "rev1" / "experiments" / "int8"
    exp_dir.mkdir(parents=True)
    drifted.to_disk(exp_dir / "STS12.json")

    report = audit_cache(cache)

    assert report.is_healthy is False
    assert report.files_scanned == 8
    assert report.valid_files == 4

    kinds = report.counts_by_kind()
    assert kinds[AuditIssueKind.CORRUPT_JSON.value] == 2
    assert kinds[AuditIssueKind.INVALID_SCHEMA.value] == 1
    assert kinds[AuditIssueKind.NON_FINITE_SCORE.value] == 1
    assert kinds[AuditIssueKind.REVISION_DRIFT.value] >= 1
    assert kinds[AuditIssueKind.INCOMPLETE_COVERAGE.value] == 1
    assert kinds[AuditIssueKind.VERSION_DRIFT.value] >= 1
    assert kinds[AuditIssueKind.INVALID_RUN_SETTINGS.value] == 1
    assert kinds[AuditIssueKind.MISSING_MODEL_META.value] == 2

    severities = {
        (i.experiment_name is not None, i.severity)
        for i in report.filter_issues(kind=AuditIssueKind.MISSING_MODEL_META)
    }
    assert (False, AuditSeverity.WARNING) in severities
    assert (True, AuditSeverity.ERROR) in severities

    df = report.to_dataframe()
    assert len(df) == len(report.issues)
    assert "(UNHEALTHY)" in report.to_markdown()


@pytest.mark.core
def test_diff_results_classification_wilcoxon_and_granularity() -> None:
    base_tasks: list[TaskResult] = []
    cand_tasks: list[TaskResult] = []
    for idx in range(12):
        name = f"SyntheticTask{idx:02d}"
        base_score = 0.70 + 0.01 * idx
        cand_score = base_score - (0.03 + 0.002 * idx)
        base_tasks.append(
            _make_task_result(
                name,
                {
                    "test": [
                        {
                            "main_score": base_score,
                            "hf_subset": "en",
                            "languages": ["eng-Latn"],
                        },
                        {
                            "main_score": base_score - 0.05,
                            "hf_subset": "de",
                            "languages": ["deu-Latn"],
                        },
                    ]
                },
            )
        )
        cand_tasks.append(
            _make_task_result(
                name,
                {
                    "test": [
                        {
                            "main_score": cand_score,
                            "hf_subset": "en",
                            "languages": ["eng-Latn"],
                        },
                        {
                            "main_score": cand_score - 0.05,
                            "hf_subset": "de",
                            "languages": ["deu-Latn"],
                        },
                    ]
                },
            )
        )

    base_tasks.append(
        _make_task_result(
            "STS12",
            {
                "test": [
                    {
                        "main_score": 0.80,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )
    )
    cand_tasks.append(
        _make_task_result(
            "STS12",
            {
                "test": [
                    {
                        "main_score": 0.80005,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )
    )
    base_tasks.append(
        _make_task_result(
            "ImprovedTask",
            {
                "test": [
                    {
                        "main_score": 0.50,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )
    )
    cand_tasks.append(
        _make_task_result(
            "ImprovedTask",
            {
                "test": [
                    {
                        "main_score": 0.55,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )
    )
    base_tasks.append(
        _make_task_result(
            "RemovedTask",
            {
                "test": [
                    {
                        "main_score": 0.60,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )
    )
    cand_tasks.append(
        _make_task_result(
            "AddedTask",
            {
                "test": [
                    {
                        "main_score": 0.65,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )
    )

    baseline = ModelResult(
        model_name="org/model", model_revision="v1", task_results=base_tasks
    )
    candidate = ModelResult(
        model_name="org/model",
        model_revision="v2",
        experiment_name="int8",
        task_results=cand_tasks,
    )

    report = diff_results(baseline, candidate, granularity="task", tolerance=1e-4)
    assert report.has_regressions is True
    assert len(report.regressions) == 12
    assert len(report.improvements) == 1
    assert len(report.unchanged) == 1
    assert len(report.added) == 1
    assert len(report.removed) == 1
    assert report.n_paired == 14
    assert report.n_nonzero == 14
    assert report.n_zero == 0
    assert report.wilcoxon_status == "computed"
    assert report.wilcoxon_p_value is not None and report.wilcoxon_p_value < 0.05

    deltas = [e.delta for e in report.regressions if e.delta is not None]
    assert deltas == sorted(deltas)
    assert report.mean_delta is not None and report.mean_delta < 0
    assert report.median_delta is not None and report.median_delta < 0

    type_summary = report.summary_by_task_type()
    assert "STS" in type_summary
    assert type_summary["STS"]["unchanged"] == 1
    assert len(report.to_dataframe()) == len(report.entries)
    assert "MTEB Run Diff Report" in report.to_markdown()
    assert report.to_dict()["granularity"] == "task"

    # Subset granularity must skip Wilcoxon to avoid pseudo-replication across task subsets
    subset_report = diff_results(
        baseline, candidate, granularity="subset", tolerance=1e-4
    )
    assert len(subset_report.entries) == 28
    assert len(subset_report.regressions) == 24
    assert subset_report.wilcoxon_p_value is None
    assert subset_report.wilcoxon_status == "skipped_non_independent_subsets"


@pytest.mark.core
def test_diff_results_invalid_incomparable_and_duplicates() -> None:
    """NaN/Inf/missing/duplicate scores -> INVALID; revision or coverage mismatch -> INCOMPARABLE."""
    base_tasks = [
        _make_task_result(
            "NanCandidateTask",
            {
                "test": [
                    {
                        "main_score": 0.80,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        ),
        _make_task_result(
            "RevMismatchTask",
            {
                "test": [
                    {
                        "main_score": 0.70,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
            dataset_revision="rev-old",
        ),
        _make_task_result(
            "CovMismatchTask",
            {
                "test": [
                    {
                        "main_score": 0.80,
                        "hf_subset": "en",
                        "languages": ["eng-Latn"],
                    },
                    {
                        "main_score": 0.60,
                        "hf_subset": "de",
                        "languages": ["deu-Latn"],
                    },
                ]
            },
        ),
        _make_task_result(
            "DupTask",
            {
                "test": [
                    {
                        "main_score": 0.50,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        ),
        _make_task_result(
            "DupTask",
            {
                "test": [
                    {
                        "main_score": 0.60,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        ),
    ]
    cand_tasks = [
        _make_task_result(
            "NanCandidateTask",
            {
                "test": [
                    {
                        "main_score": float("nan"),
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        ),
        _make_task_result(
            "RevMismatchTask",
            {
                "test": [
                    {
                        "main_score": 0.55,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
            dataset_revision="rev-new",
        ),
        _make_task_result(
            "CovMismatchTask",
            {
                "test": [
                    {
                        "main_score": 0.80,
                        "hf_subset": "en",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        ),
        _make_task_result(
            "DupTask",
            {
                "test": [
                    {
                        "main_score": 0.55,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        ),
    ]

    baseline = ModelResult(model_name="m", model_revision="r1", task_results=base_tasks)
    candidate = ModelResult(
        model_name="m", model_revision="r2", task_results=cand_tasks
    )

    report = diff_results(baseline, candidate)
    by_task = {e.task_name: e for e in report.entries}

    assert by_task["NanCandidateTask"].status is DiffStatus.INVALID
    assert "non_finite_score" in (by_task["NanCandidateTask"].reason or "")
    assert by_task["DupTask"].status is DiffStatus.INVALID
    assert "duplicate_key" in (by_task["DupTask"].reason or "")
    assert by_task["RevMismatchTask"].status is DiffStatus.INCOMPARABLE
    assert "dataset_revision_mismatch" in (by_task["RevMismatchTask"].reason or "")
    assert by_task["CovMismatchTask"].status is DiffStatus.INCOMPARABLE
    assert "coverage_mismatch" in (by_task["CovMismatchTask"].reason or "")
    assert len(report.invalid) == 2
    assert len(report.incomparable) == 2
    assert len(report.unchanged) == 0
    assert report.n_paired == 0
    assert report.wilcoxon_status == "no_paired_tasks"

    # Explicit opt-in allows comparing revision/coverage-mismatched tasks
    forced = diff_results(baseline, candidate, allow_incomparable=True)
    forced_by_task = {e.task_name: e for e in forced.entries}
    assert forced_by_task["RevMismatchTask"].status is DiffStatus.REGRESSION
    assert forced_by_task["CovMismatchTask"].status is DiffStatus.IMPROVEMENT


@pytest.mark.core
def test_diff_results_edge_cases() -> None:
    tr_zero = _make_task_result(
        "ZeroTask",
        {
            "test": [
                {"main_score": 0.0, "hf_subset": "default", "languages": ["eng-Latn"]}
            ]
        },
    )
    mr1 = ModelResult(model_name="m", model_revision="r1", task_results=[tr_zero])
    mr2 = ModelResult(model_name="m", model_revision="r2", task_results=[tr_zero])

    report = diff_results(mr1, mr2)
    assert report.has_regressions is False
    assert report.wilcoxon_p_value is None
    assert report.wilcoxon_status == "all_zero_deltas"
    assert report.n_paired == 1
    assert report.n_zero == 1
    assert report.entries[0].status is DiffStatus.UNCHANGED
    assert report.entries[0].relative_delta is None

    for bad_tol in (-0.1, float("nan"), float("inf")):
        with pytest.raises(
            ValueError, match="tolerance must be finite and non-negative"
        ):
            diff_results(mr1, mr2, tolerance=bad_tol)

    with pytest.raises(ValueError, match="Unsupported granularity"):
        diff_results(mr1, mr2, granularity="invalid")  # type: ignore[arg-type]


@pytest.mark.core
def test_diff_cache_runs_settings_drift_missing_settings_and_local_priority(
    tmp_path: Path,
) -> None:
    cache = ResultCache(cache_path=tmp_path)
    base_meta = _make_meta("org/model", "rev1")
    cand_meta = _make_meta("org/model", "rev1", experiment_kwargs={"precision": "int8"})

    tr_base = _make_task_result(
        "STS12",
        {
            "test": [
                {"main_score": 0.80, "hf_subset": "default", "languages": ["eng-Latn"]}
            ]
        },
    )
    tr_cand = _make_task_result(
        "STS12",
        {
            "test": [
                {"main_score": 0.77, "hf_subset": "default", "languages": ["eng-Latn"]}
            ]
        },
    )
    cache.save_to_cache(
        tr_base, base_meta, encode_kwargs={"batch_size": 32, "precision": "float32"}
    )
    cache.save_to_cache(
        tr_cand, cand_meta, encode_kwargs={"batch_size": 64, "precision": "int8"}
    )

    # Also write a conflicting remote copy for base_meta: local must win deterministically
    remote_dir = tmp_path / "remote" / "results" / "org__model" / "rev1"
    remote_dir.mkdir(parents=True)
    tr_remote_stale = _make_task_result(
        "STS12",
        {
            "test": [
                {"main_score": 0.10, "hf_subset": "default", "languages": ["eng-Latn"]}
            ]
        },
    )
    tr_remote_stale.to_disk(remote_dir / "STS12.json")

    report = cache.diff_runs(base_meta, cand_meta, include_remote=True)
    assert report.has_regressions is True
    assert len(report.regressions) == 1
    assert report.regressions[0].baseline_score == pytest.approx(0.80)
    assert report.regressions[0].delta == pytest.approx(-0.03)
    assert report.settings_comparison_status == "comparable"

    drift_fields = {
        d.field: (d.baseline_value, d.candidate_value) for d in report.settings_drift
    }
    assert drift_fields["encode_kwargs.batch_size"] == (32, 64)
    assert drift_fields["encode_kwargs.precision"] == ("float32", "int8")
    assert "Run Settings Comparison" in report.to_markdown()

    # Removing candidate's run_settings.jsonl surfaces explicit missing_candidate status
    cand_settings = (
        tmp_path
        / "results"
        / "org__model"
        / "rev1"
        / "experiments"
        / "precision_int8"
        / "run_settings.jsonl"
    )
    cand_settings.unlink()
    missing_report = cache.diff_runs(base_meta, cand_meta, include_remote=False)
    assert missing_report.settings_comparison_status == "missing_candidate"
    assert missing_report.settings_drift == []

    # Missing model raises ValueError
    with pytest.raises(ValueError, match="No cached results found"):
        cache.diff_runs("org/nonexistent", cand_meta, include_remote=False)

    # Ambiguous multiple revisions for a plain string model raises ValueError
    rev2_meta = _make_meta("org/model", "rev2")
    cache.save_to_cache(tr_base, rev2_meta)
    with pytest.raises(ValueError, match="Multiple cached runs matched"):
        cache.diff_runs("org/model", cand_meta, include_remote=False)


def test_end_to_end_mock_encoder_audit_and_diff(tmp_path: Path) -> None:
    """End-to-end offline pipeline: evaluate mock encoder -> audit cache -> diff experiment."""
    from mteb.mocks.mock_tasks import MockSTSTask

    cache = ResultCache(cache_path=tmp_path)
    task = MockSTSTask()

    base_model = mteb.get_model("mteb/baseline-random-encoder")
    exp_model = mteb.get_model("mteb/baseline-random-encoder", mode="alt")

    mteb.evaluate(
        base_model,
        task,
        cache=cache,
        encode_kwargs={"batch_size": 16},
        show_progress_bar=False,
    )
    mteb.evaluate(
        exp_model,
        task,
        cache=cache,
        encode_kwargs={"batch_size": 32},
        show_progress_bar=False,
    )

    audit_report = cache.audit(check_registry=False)
    assert audit_report.is_healthy is True
    assert audit_report.files_scanned == 2
    assert audit_report.valid_files == 2

    diff_report = cache.diff_runs(
        base_model.mteb_model_meta,
        exp_model.mteb_model_meta,
        include_remote=False,
    )
    assert len(diff_report.entries) == 1
    assert diff_report.entries[0].task_name == task.metadata.name
    assert diff_report.settings_comparison_status == "comparable"
    drift_fields = {d.field for d in diff_report.settings_drift}
    assert "encode_kwargs.batch_size" in drift_fields
