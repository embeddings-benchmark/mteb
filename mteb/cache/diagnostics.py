"""Cache integrity auditing and cross-run regression diagnostics for MTEB."""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mteb._helpful_enum import HelpfulStrEnum
from mteb.results.model_result import ModelResult
from mteb.results.task_result import (
    TaskResult,
    _expand_run_settings_entry,
    _read_run_settings_from_file,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    import pandas as pd

    from mteb.abstasks import AbsTask
    from mteb.cache.result_cache import ResultCache
    from mteb.models import ModelMeta

logger = logging.getLogger(__name__)

_EXPERIMENTS_FOLDER_NAME = "experiments"
_MISSING: Any = object()

WilcoxonStatus = Literal[
    "computed",
    "no_paired_tasks",
    "all_zero_deltas",
    "skipped_non_independent_subsets",
    "non_finite_result",
]
SettingsComparisonStatus = Literal[
    "not_checked",
    "comparable",
    "missing_baseline",
    "missing_candidate",
    "missing_both",
]


class AuditSeverity(HelpfulStrEnum):
    """Severity level for a cache integrity audit finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class AuditIssueKind(HelpfulStrEnum):
    """Category of issue detected during a cache integrity audit."""

    CORRUPT_JSON = "corrupt_json"
    INVALID_SCHEMA = "invalid_schema"
    NON_FINITE_SCORE = "non_finite_score"
    MISSING_MODEL_META = "missing_model_meta"
    INCOMPLETE_COVERAGE = "incomplete_coverage"
    REVISION_DRIFT = "revision_drift"
    VERSION_DRIFT = "version_drift"
    INVALID_RUN_SETTINGS = "invalid_run_settings"


class DiffStatus(HelpfulStrEnum):
    """Classification of a task or subset score change between two runs."""

    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    UNCHANGED = "unchanged"
    ADDED = "added"
    REMOVED = "removed"
    INVALID = "invalid"
    INCOMPARABLE = "incomparable"


class AuditIssue(BaseModel):
    """A single finding produced by auditing a result cache."""

    model_config = ConfigDict(protected_namespaces=())

    severity: AuditSeverity
    kind: AuditIssueKind
    message: str
    path: str
    model_name: str | None = None
    model_revision: str | None = None
    experiment_name: str | None = None
    task_name: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CacheAuditReport(BaseModel):
    """Structured integrity report for an MTEB :class:`~mteb.cache.ResultCache`."""

    cache_path: str
    files_scanned: int
    valid_files: int
    issues: list[AuditIssue] = Field(default_factory=list)

    @property
    def error_count(self) -> int:
        """Number of error-level findings."""
        return sum(1 for issue in self.issues if issue.severity is AuditSeverity.ERROR)

    @property
    def warning_count(self) -> int:
        """Number of warning-level findings."""
        return sum(
            1 for issue in self.issues if issue.severity is AuditSeverity.WARNING
        )

    @property
    def info_count(self) -> int:
        """Number of info-level findings."""
        return sum(1 for issue in self.issues if issue.severity is AuditSeverity.INFO)

    @property
    def is_healthy(self) -> bool:
        """Whether the audited cache contains zero error-level issues."""
        return self.error_count == 0

    def counts_by_kind(self) -> dict[str, int]:
        """Count findings grouped by :class:`AuditIssueKind` value.

        Returns:
            Mapping from issue kind string to occurrence count.
        """
        counts: dict[str, int] = defaultdict(int)
        for issue in self.issues:
            counts[issue.kind.value] += 1
        return dict(sorted(counts.items()))

    def filter_issues(
        self,
        *,
        severity: AuditSeverity | str | None = None,
        kind: AuditIssueKind | str | None = None,
        task_name: str | None = None,
    ) -> list[AuditIssue]:
        """Filter audit findings by severity, kind, and/or task name.

        Args:
            severity: Keep only issues matching this severity.
            kind: Keep only issues matching this issue kind.
            task_name: Keep only issues matching this task name.

        Returns:
            Matching :class:`AuditIssue` entries in original order.
        """
        sev_enum = (
            AuditSeverity.from_str(severity) if isinstance(severity, str) else severity
        )
        kind_enum = AuditIssueKind.from_str(kind) if isinstance(kind, str) else kind
        return [
            issue
            for issue in self.issues
            if (sev_enum is None or issue.severity is sev_enum)
            and (kind_enum is None or issue.kind is kind_enum)
            and (task_name is None or issue.task_name == task_name)
        ]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert audit issues to a pandas DataFrame.

        Returns:
            DataFrame with one row per finding.
        """
        import pandas as pd

        columns = [
            "severity",
            "kind",
            "model_name",
            "model_revision",
            "experiment_name",
            "task_name",
            "message",
            "path",
        ]
        if not self.issues:
            return pd.DataFrame(columns=columns)
        rows = [
            {
                "severity": issue.severity.value,
                "kind": issue.kind.value,
                "model_name": issue.model_name,
                "model_revision": issue.model_revision,
                "experiment_name": issue.experiment_name,
                "task_name": issue.task_name,
                "message": issue.message,
                "path": issue.path,
            }
            for issue in self.issues
        ]
        return pd.DataFrame(rows, columns=columns)

    def to_markdown(self) -> str:
        """Render a concise Markdown summary of the cache audit report.

        Returns:
            Markdown-formatted audit report string.
        """
        if self.files_scanned == 0:
            status = "EMPTY"
        elif self.is_healthy:
            status = "HEALTHY"
        else:
            status = "UNHEALTHY"
        lines = [
            f"# MTEB Cache Audit Report ({status})",
            "",
            f"- **Cache path:** `{self.cache_path}`",
            f"- **Files scanned:** {self.files_scanned} ({self.valid_files} valid)",
            (
                f"- **Findings:** {self.error_count} errors, "
                f"{self.warning_count} warnings, {self.info_count} info"
            ),
        ]
        if not self.issues:
            return "\n".join(lines)

        lines.extend(
            [
                "",
                "| Severity | Kind | Task | Message |",
                "| --- | --- | --- | --- |",
            ]
        )
        for issue in self.issues:
            task = issue.task_name or "-"
            msg = issue.message.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {issue.severity.value} | {issue.kind.value} | {task} | {msg} |"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report to a JSON-compatible dictionary."""
        return self.model_dump(mode="json")


class SettingsDrift(BaseModel):
    """Difference in recorded ``run_settings.jsonl`` metadata between two runs."""

    task_name: str
    split: str
    subset: str
    field: str
    baseline_value: Any = None
    candidate_value: Any = None


class TaskDiffEntry(BaseModel):
    """Score comparison for a single task or ``(task, split, subset)`` entry.

    Attributes:
        relative_delta: ``delta / abs(baseline_score)`` when ``baseline_score != 0``;
            ``None`` when the baseline score is zero or either score is unavailable.
        reason: Optional explanation when ``status`` is ``invalid`` or ``incomparable``.
    """

    task_name: str
    task_type: str | None = None
    split: str | None = None
    subset: str | None = None
    baseline_score: float | None = None
    candidate_score: float | None = None
    delta: float | None = None
    relative_delta: float | None = None
    status: DiffStatus
    reason: str | None = None


class RunDiffReport(BaseModel):
    """Structured cross-run comparison and regression report."""

    baseline_label: str
    candidate_label: str
    granularity: Literal["task", "subset"]
    tolerance: float
    entries: list[TaskDiffEntry] = Field(default_factory=list)
    settings_drift: list[SettingsDrift] = Field(default_factory=list)
    settings_comparison_status: SettingsComparisonStatus = "not_checked"
    n_paired: int = 0
    n_nonzero: int = 0
    n_zero: int = 0
    mean_delta: float | None = None
    median_delta: float | None = None
    wilcoxon_statistic: float | None = None
    wilcoxon_p_value: float | None = None
    wilcoxon_status: WilcoxonStatus = "no_paired_tasks"

    @property
    def regressions(self) -> list[TaskDiffEntry]:
        """Entries that regressed beyond ``tolerance``, ordered worst first."""
        return sorted(
            [e for e in self.entries if e.status is DiffStatus.REGRESSION],
            key=lambda e: e.delta if e.delta is not None else 0.0,
        )

    @property
    def improvements(self) -> list[TaskDiffEntry]:
        """Entries that improved beyond ``tolerance``, ordered largest gain first."""
        return sorted(
            [e for e in self.entries if e.status is DiffStatus.IMPROVEMENT],
            key=lambda e: e.delta if e.delta is not None else 0.0,
            reverse=True,
        )

    @property
    def unchanged(self) -> list[TaskDiffEntry]:
        """Entries whose finite absolute delta is within ``tolerance``."""
        return [e for e in self.entries if e.status is DiffStatus.UNCHANGED]

    @property
    def added(self) -> list[TaskDiffEntry]:
        """Entries present only in the candidate run."""
        return [e for e in self.entries if e.status is DiffStatus.ADDED]

    @property
    def removed(self) -> list[TaskDiffEntry]:
        """Entries present only in the baseline run."""
        return [e for e in self.entries if e.status is DiffStatus.REMOVED]

    @property
    def invalid(self) -> list[TaskDiffEntry]:
        """Entries excluded due to missing, non-finite, unparsable, or duplicate scores."""
        return [e for e in self.entries if e.status is DiffStatus.INVALID]

    @property
    def incomparable(self) -> list[TaskDiffEntry]:
        """Entries excluded due to dataset revision or split/subset coverage mismatch."""
        return [e for e in self.entries if e.status is DiffStatus.INCOMPARABLE]

    @property
    def has_regressions(self) -> bool:
        """Whether at least one regression beyond ``tolerance`` was detected."""
        return any(e.status is DiffStatus.REGRESSION for e in self.entries)

    def summary_by_task_type(self) -> dict[str, dict[str, Any]]:
        """Aggregate score deltas and status counts per task type.

        Returns:
            Mapping from task type name (or ``"Unknown"``) to summary counts
            and mean delta over comparable finite pairs.
        """
        grouped: dict[str, list[TaskDiffEntry]] = defaultdict(list)
        for entry in self.entries:
            grouped[entry.task_type or "Unknown"].append(entry)

        summary: dict[str, dict[str, Any]] = {}
        for task_type in sorted(grouped):
            items = grouped[task_type]
            deltas = [e.delta for e in items if e.delta is not None]
            summary[task_type] = {
                "count": len(items),
                "paired": len(deltas),
                "regressions": sum(
                    1 for e in items if e.status is DiffStatus.REGRESSION
                ),
                "improvements": sum(
                    1 for e in items if e.status is DiffStatus.IMPROVEMENT
                ),
                "unchanged": sum(1 for e in items if e.status is DiffStatus.UNCHANGED),
                "invalid": sum(1 for e in items if e.status is DiffStatus.INVALID),
                "incomparable": sum(
                    1 for e in items if e.status is DiffStatus.INCOMPARABLE
                ),
                "mean_delta": float(np.mean(deltas)) if deltas else None,
            }
        return summary

    def to_dataframe(self) -> pd.DataFrame:
        """Convert diff entries to a pandas DataFrame.

        Returns:
            DataFrame with one row per compared task or subset.
        """
        import pandas as pd

        columns = [
            "task_name",
            "task_type",
            "split",
            "subset",
            "baseline_score",
            "candidate_score",
            "delta",
            "relative_delta",
            "status",
            "reason",
        ]
        if not self.entries:
            return pd.DataFrame(columns=columns)
        rows = [
            {
                "task_name": e.task_name,
                "task_type": e.task_type,
                "split": e.split,
                "subset": e.subset,
                "baseline_score": e.baseline_score,
                "candidate_score": e.candidate_score,
                "delta": e.delta,
                "relative_delta": e.relative_delta,
                "status": e.status.value,
                "reason": e.reason,
            }
            for e in self.entries
        ]
        return pd.DataFrame(rows, columns=columns)

    def to_markdown(self) -> str:
        """Render a concise Markdown summary of the cross-run diff report.

        Returns:
            Markdown-formatted regression diagnostic report.
        """
        lines = [
            "# MTEB Run Diff Report",
            "",
            f"- **Baseline:** `{self.baseline_label}`",
            f"- **Candidate:** `{self.candidate_label}`",
            f"- **Granularity:** `{self.granularity}` (tolerance={self.tolerance:g})",
            (
                f"- **Counts:** {len(self.regressions)} regressions, "
                f"{len(self.improvements)} improvements, "
                f"{len(self.unchanged)} unchanged, "
                f"{len(self.added)} added, {len(self.removed)} removed, "
                f"{len(self.invalid)} invalid, {len(self.incomparable)} incomparable"
            ),
        ]
        if self.mean_delta is not None and self.median_delta is not None:
            stat_line = (
                f"- **Paired Delta (n={self.n_paired}, non-zero={self.n_nonzero}, "
                f"zero={self.n_zero}):** mean={self.mean_delta:+.6f}, "
                f"median={self.median_delta:+.6f}"
            )
            if self.wilcoxon_p_value is not None:
                stat_line += f", Wilcoxon p={self.wilcoxon_p_value:.4g}"
            else:
                stat_line += f", Wilcoxon={self.wilcoxon_status}"
            lines.append(stat_line)
        if self.settings_comparison_status != "not_checked":
            lines.append(
                f"- **Run Settings Comparison:** {self.settings_comparison_status} "
                f"({len(self.settings_drift)} field(s) differ)"
            )

        if self.entries:
            lines.extend(
                [
                    "",
                    "| Task | Split | Subset | Baseline | Candidate | Delta | Status | Reason |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for entry in self.entries:
                base_str = (
                    f"{entry.baseline_score:.4f}"
                    if entry.baseline_score is not None
                    else "-"
                )
                cand_str = (
                    f"{entry.candidate_score:.4f}"
                    if entry.candidate_score is not None
                    else "-"
                )
                delta_str = f"{entry.delta:+.4f}" if entry.delta is not None else "-"
                reason_str = entry.reason.replace("|", "\\|") if entry.reason else "-"
                lines.append(
                    f"| {entry.task_name} | {entry.split or '-'} | {entry.subset or '-'} "
                    f"| {base_str} | {cand_str} | {delta_str} | {entry.status.value} "
                    f"| {reason_str} |"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the diff report to a JSON-compatible dictionary."""
        return self.model_dump(mode="json")


def _extract_path_identity(
    path: Path,
) -> tuple[str | None, str | None, str | None]:
    """Derive ``(model_name, revision, experiment_name)`` from a result JSON path."""
    parts = path.parts
    if _EXPERIMENTS_FOLDER_NAME in parts:
        exp_idx = parts.index(_EXPERIMENTS_FOLDER_NAME)
        experiment_name = path.parent.name
        revision = parts[exp_idx - 1] if exp_idx >= 1 else None
        model_dir = parts[exp_idx - 2] if exp_idx >= 2 else None
        model_name = model_dir.replace("__", "/") if model_dir else None
        return model_name, revision, experiment_name
    revision = path.parent.name if path.parent else None
    model_dir = path.parent.parent.name if path.parent and path.parent.parent else None
    model_name = model_dir.replace("__", "/") if model_dir else None
    return model_name, revision, None


def _find_non_finite_keys(obj: Any, prefix: str = "") -> list[str]:  # noqa: ANN401
    """Recursively locate metric paths containing NaN or infinite float values."""
    bad_keys: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad_keys.append(prefix or "<value>")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            bad_keys.extend(_find_non_finite_keys(value, child_prefix))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            child_prefix = f"{prefix}[{idx}]"
            bad_keys.extend(_find_non_finite_keys(value, child_prefix))
    return bad_keys


def _audit_run_settings_file(
    run_settings_path: Path,
    *,
    model_name: str | None,
    model_revision: str | None,
    experiment_name: str | None,
) -> list[AuditIssue]:
    """Validate JSONL syntax in a ``run_settings.jsonl`` file."""
    if not run_settings_path.exists():
        return []
    try:
        raw_lines = run_settings_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [
            AuditIssue(
                severity=AuditSeverity.WARNING,
                kind=AuditIssueKind.INVALID_RUN_SETTINGS,
                message=f"Unreadable run_settings.jsonl: {exc}",
                path=str(run_settings_path),
                model_name=model_name,
                model_revision=model_revision,
                experiment_name=experiment_name,
            )
        ]

    malformed_lines: list[int] = []
    for lineno, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            malformed_lines.append(lineno)
            continue
        if not isinstance(parsed, dict):
            malformed_lines.append(lineno)
    if not malformed_lines:
        return []
    return [
        AuditIssue(
            severity=AuditSeverity.WARNING,
            kind=AuditIssueKind.INVALID_RUN_SETTINGS,
            message=(
                f"Malformed JSONL entries in run_settings.jsonl at line(s): "
                f"{malformed_lines}"
            ),
            path=str(run_settings_path),
            model_name=model_name,
            model_revision=model_revision,
            experiment_name=experiment_name,
            details={"lines": malformed_lines},
        )
    ]


def _audit_directory_metadata(
    parent_dir: Path,
    *,
    model_name: str | None,
    model_revision: str | None,
    experiment_name: str | None,
    check_run_settings: bool,
) -> tuple[list[AuditIssue], str | None, str | None]:
    """Audit ``model_meta.json`` and ``run_settings.jsonl`` once per result directory.

    Returns:
        Tuple of ``(issues, canonical_model_name, canonical_revision)``.
    """
    issues: list[AuditIssue] = []
    canonical_name = model_name
    canonical_rev = model_revision
    meta_path = parent_dir / "model_meta.json"
    if not meta_path.exists():
        severity = (
            AuditSeverity.ERROR
            if experiment_name is not None
            else AuditSeverity.WARNING
        )
        issues.append(
            AuditIssue(
                severity=severity,
                kind=AuditIssueKind.MISSING_MODEL_META,
                message=(
                    f"Missing model_meta.json in "
                    f"{'experiment' if experiment_name else 'revision'} folder."
                ),
                path=str(meta_path),
                model_name=canonical_name,
                model_revision=canonical_rev,
                experiment_name=experiment_name,
            )
        )
    else:
        try:
            meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta_raw, dict):
                raise ValueError("Top-level JSON value must be an object.")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            issues.append(
                AuditIssue(
                    severity=AuditSeverity.ERROR,
                    kind=AuditIssueKind.CORRUPT_JSON,
                    message=f"Corrupt model_meta.json: {exc}",
                    path=str(meta_path),
                    model_name=canonical_name,
                    model_revision=canonical_rev,
                    experiment_name=experiment_name,
                )
            )
        else:
            raw_name = meta_raw.get("name")
            raw_rev = meta_raw.get("revision")
            if not isinstance(raw_name, str) or not raw_name:
                issues.append(
                    AuditIssue(
                        severity=AuditSeverity.ERROR,
                        kind=AuditIssueKind.INVALID_SCHEMA,
                        message="model_meta.json is missing a non-empty string 'name'.",
                        path=str(meta_path),
                        model_name=canonical_name,
                        model_revision=canonical_rev,
                        experiment_name=experiment_name,
                    )
                )
            else:
                canonical_name = raw_name
                expected_dir = raw_name.replace("/", "__").replace(" ", "_")
                actual_dir = (
                    parent_dir.parent.parent.parent.name
                    if experiment_name is not None
                    else parent_dir.parent.name
                )
                if actual_dir != expected_dir:
                    issues.append(
                        AuditIssue(
                            severity=AuditSeverity.WARNING,
                            kind=AuditIssueKind.INVALID_SCHEMA,
                            message=(
                                f"model_meta.json name '{raw_name}' does not match "
                                f"directory '{actual_dir}'."
                            ),
                            path=str(meta_path),
                            model_name=canonical_name,
                            model_revision=canonical_rev,
                            experiment_name=experiment_name,
                        )
                    )
            if raw_rev is not None and not isinstance(raw_rev, str):
                issues.append(
                    AuditIssue(
                        severity=AuditSeverity.ERROR,
                        kind=AuditIssueKind.INVALID_SCHEMA,
                        message="model_meta.json 'revision' must be a string or null.",
                        path=str(meta_path),
                        model_name=canonical_name,
                        model_revision=canonical_rev,
                        experiment_name=experiment_name,
                    )
                )
            elif isinstance(raw_rev, str):
                canonical_rev = raw_rev

    if check_run_settings:
        issues.extend(
            _audit_run_settings_file(
                parent_dir / "run_settings.jsonl",
                model_name=canonical_name,
                model_revision=canonical_rev,
                experiment_name=experiment_name,
            )
        )
    return issues, canonical_name, canonical_rev


def _audit_against_registry(
    task_result: TaskResult,
    *,
    path: Path,
    model_name: str | None,
    model_revision: str | None,
    experiment_name: str | None,
    tasks_registry: dict[str, type[AbsTask]],
) -> list[AuditIssue]:
    """Check cached task result against the registered task's metadata."""
    task_cls = tasks_registry.get(task_result.task_name)
    if task_cls is None:
        return []

    from mteb.abstasks.aggregated_task import AbsTaskAggregate

    issues: list[AuditIssue] = []
    meta = task_cls.metadata

    expected_rev = meta.revision
    if expected_rev and task_result.dataset_revision != expected_rev:
        issues.append(
            AuditIssue(
                severity=AuditSeverity.WARNING,
                kind=AuditIssueKind.REVISION_DRIFT,
                message=(
                    f"Cached dataset_revision '{task_result.dataset_revision}' "
                    f"differs from current task metadata revision '{expected_rev}'."
                ),
                path=str(path),
                model_name=model_name,
                model_revision=model_revision,
                experiment_name=experiment_name,
                task_name=task_result.task_name,
                details={
                    "cached_revision": task_result.dataset_revision,
                    "expected_revision": expected_rev,
                },
            )
        )

    expected_splits = list(meta.eval_splits)
    expected_subsets = set(meta.hf_subsets)
    is_aggregate = issubclass(task_cls, AbsTaskAggregate)

    missing_by_split: dict[str, list[str]] = {}
    for split in expected_splits:
        if split not in task_result.scores:
            missing_by_split[split] = sorted(expected_subsets)
            continue
        present_subsets = {
            entry["hf_subset"]
            for entry in task_result.scores[split]
            if entry.get("main_score") is not None
        }
        if is_aggregate and "default" in present_subsets:
            continue
        missing_subsets = sorted(expected_subsets - present_subsets)
        if missing_subsets:
            missing_by_split[split] = missing_subsets

    if missing_by_split:
        issues.append(
            AuditIssue(
                severity=AuditSeverity.WARNING,
                kind=AuditIssueKind.INCOMPLETE_COVERAGE,
                message=f"Missing required splits/subsets: {missing_by_split}",
                path=str(path),
                model_name=model_name,
                model_revision=model_revision,
                experiment_name=experiment_name,
                task_name=task_result.task_name,
                details={"missing": missing_by_split},
            )
        )
    return issues


def audit_cache(  # noqa: PLR0914
    cache: ResultCache,
    *,
    models: Sequence[str] | Iterable[ModelMeta] | None = None,
    tasks: Sequence[str] | Iterable[AbsTask] | None = None,
    include_remote: bool = False,
    include_experiments: bool = True,
    check_registry: bool = True,
    check_run_settings: bool = True,
) -> CacheAuditReport:
    """Perform a read-only per-file isolated integrity audit of a :class:`ResultCache`.

    Each result file is inspected in isolation via :meth:`TaskResult.from_disk`
    (preserving historic pre-v1.11 compatibility) so a single corrupt JSON or
    schema error never aborts the scan.

    Args:
        cache: The :class:`~mteb.cache.ResultCache` instance to inspect.
        models: Optional model name or :class:`ModelMeta` filter.
        tasks: Optional task name or :class:`AbsTask` filter.
        include_remote: Whether to also scan cloned remote results.
        include_experiments: Whether to scan ``experiments/`` subdirectories.
        check_registry: Compare cached revisions and split/subset coverage
            against registered task metadata.
        check_run_settings: Validate ``run_settings.jsonl`` files when present.

    Returns:
        A :class:`CacheAuditReport` summarizing all scanned files and findings.
    """
    from mteb.cache.result_cache import LoadExperimentEnum

    load_exp = (
        LoadExperimentEnum.MATCH_NAME
        if include_experiments
        else LoadExperimentEnum.NO_EXPERIMENTS
    )
    paths = sorted(
        cache.get_cache_paths(
            models=models,
            tasks=tasks,
            require_model_meta=False,
            include_remote=include_remote,
            load_experiments=load_exp,
        )
    )

    tasks_registry: dict[str, type[AbsTask]] = {}
    if check_registry:
        from mteb.get_tasks import _TASKS_REGISTRY

        tasks_registry = _TASKS_REGISTRY

    issues: list[AuditIssue] = []
    audited_dirs: dict[Path, tuple[str | None, str | None]] = {}
    valid_files = 0

    for path in paths:
        path_model_name, path_revision, experiment_name = _extract_path_identity(path)
        if path.parent not in audited_dirs:
            dir_issues, canon_name, canon_rev = _audit_directory_metadata(
                path.parent,
                model_name=path_model_name,
                model_revision=path_revision,
                experiment_name=experiment_name,
                check_run_settings=check_run_settings,
            )
            issues.extend(dir_issues)
            audited_dirs[path.parent] = (canon_name, canon_rev)
        model_name, model_revision = audited_dirs[path.parent]

        try:
            raw_text = path.read_text(encoding="utf-8")
            raw_obj = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            issues.append(
                AuditIssue(
                    severity=AuditSeverity.ERROR,
                    kind=AuditIssueKind.CORRUPT_JSON,
                    message=f"Failed to parse JSON: {exc}",
                    path=str(path),
                    model_name=model_name,
                    model_revision=model_revision,
                    experiment_name=experiment_name,
                    task_name=path.stem,
                )
            )
            continue

        if not isinstance(raw_obj, dict):
            issues.append(
                AuditIssue(
                    severity=AuditSeverity.ERROR,
                    kind=AuditIssueKind.CORRUPT_JSON,
                    message="Top-level JSON value must be an object.",
                    path=str(path),
                    model_name=model_name,
                    model_revision=model_revision,
                    experiment_name=experiment_name,
                    task_name=path.stem,
                )
            )
            continue

        try:
            task_result = TaskResult.from_disk(path, load_historic_data=True)
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            issues.append(
                AuditIssue(
                    severity=AuditSeverity.ERROR,
                    kind=AuditIssueKind.INVALID_SCHEMA,
                    message=f"TaskResult schema validation failed: {exc}",
                    path=str(path),
                    model_name=model_name,
                    model_revision=model_revision,
                    experiment_name=experiment_name,
                    task_name=raw_obj.get(
                        "task_name", raw_obj.get("mteb_dataset_name", path.stem)
                    ),
                )
            )
            continue

        non_finite_keys = _find_non_finite_keys(task_result.scores)
        if non_finite_keys:
            issues.append(
                AuditIssue(
                    severity=AuditSeverity.ERROR,
                    kind=AuditIssueKind.NON_FINITE_SCORE,
                    message=(
                        f"Found {len(non_finite_keys)} non-finite (NaN/Inf) score "
                        f"entry(ies): {non_finite_keys[:5]}"
                    ),
                    path=str(path),
                    model_name=model_name,
                    model_revision=model_revision,
                    experiment_name=experiment_name,
                    task_name=task_result.task_name,
                    details={"keys": non_finite_keys},
                )
            )
        else:
            valid_files += 1

        if task_result.mteb_version and "-" in task_result.mteb_version:
            issues.append(
                AuditIssue(
                    severity=AuditSeverity.INFO,
                    kind=AuditIssueKind.VERSION_DRIFT,
                    message=(
                        f"Subsets were evaluated across multiple MTEB versions "
                        f"({task_result.mteb_version})."
                    ),
                    path=str(path),
                    model_name=model_name,
                    model_revision=model_revision,
                    experiment_name=experiment_name,
                    task_name=task_result.task_name,
                    details={"mteb_version": task_result.mteb_version},
                )
            )

        if check_registry:
            issues.extend(
                _audit_against_registry(
                    task_result,
                    path=path,
                    model_name=model_name,
                    model_revision=model_revision,
                    experiment_name=experiment_name,
                    tasks_registry=tasks_registry,
                )
            )

    return CacheAuditReport(
        cache_path=str(cache.cache_path),
        files_scanned=len(paths),
        valid_files=valid_files,
        issues=issues,
    )


def _extract_scores_map(
    model_result: ModelResult,
    granularity: Literal["task", "subset"],
) -> tuple[
    dict[tuple[str, str | None, str | None], tuple[float | None, str | None]],
    dict[str, tuple[str, frozenset[tuple[str, str]]]],
]:
    """Extract normalized scores, invalid reasons, and per-task provenance.

    Returns:
        A tuple ``(scores_map, task_provenance)`` where:
        - ``scores_map`` maps ``(task, split, subset)`` to ``(finite_score, invalid_reason)``.
        - ``task_provenance`` maps ``task_name`` to ``(dataset_revision, covered_cells)``.
    """
    scores: dict[
        tuple[str, str | None, str | None], tuple[float | None, str | None]
    ] = {}
    provenance: dict[str, tuple[str, frozenset[tuple[str, str]]]] = {}

    for task_res in model_result.task_results:
        cells = frozenset(
            (split, str(entry.get("hf_subset", "default")))
            for split, split_entries in task_res.scores.items()
            for entry in split_entries
        )
        provenance[task_res.task_name] = (task_res.dataset_revision, cells)

        if granularity == "task":
            key: tuple[str, str | None, str | None] = (task_res.task_name, None, None)
            if key in scores:
                scores[key] = (None, "duplicate_key")
                continue
            try:
                raw_score = task_res.get_score()
                if raw_score is None:
                    scores[key] = (None, "missing_score")
                else:
                    val = float(raw_score)
                    if not math.isfinite(val):
                        scores[key] = (None, "non_finite_score")
                    else:
                        scores[key] = (val, None)
            except (ValueError, TypeError):
                scores[key] = (None, "aggregation_failed")
        else:
            for split, split_entries in task_res.scores.items():
                for entry in split_entries:
                    subset = str(entry.get("hf_subset", "default"))
                    sub_key: tuple[str, str | None, str | None] = (
                        task_res.task_name,
                        split,
                        subset,
                    )
                    if sub_key in scores:
                        scores[sub_key] = (None, "duplicate_key")
                        continue
                    raw_val = entry.get("main_score")
                    if raw_val is None:
                        scores[sub_key] = (None, "missing_score")
                        continue
                    try:
                        fval = float(raw_val)
                    except (ValueError, TypeError):
                        scores[sub_key] = (None, "invalid_score_value")
                        continue
                    if not math.isfinite(fval):
                        scores[sub_key] = (None, "non_finite_score")
                    else:
                        scores[sub_key] = (fval, None)
    return scores, provenance


def _format_run_label(model_result: ModelResult) -> str:
    """Build a human-readable identifier for a :class:`ModelResult`."""
    rev = model_result.model_revision or "unknown"
    label = f"{model_result.model_name}@{rev}"
    if model_result.experiment_name:
        label = f"{label} ({model_result.experiment_name})"
    return label


def _compute_wilcoxon(
    deltas: list[float],
    granularity: Literal["task", "subset"],
) -> tuple[float | None, float | None, WilcoxonStatus]:
    """Compute a two-sided Wilcoxon signed-rank test on task-level paired deltas.

    Skipped for ``granularity="subset"`` because subsets of the same task share
    the same model, task implementation, and evaluation pipeline and are not
    independent experimental units.
    """
    if granularity != "task":
        return None, None, "skipped_non_independent_subsets"
    if not deltas:
        return None, None, "no_paired_tasks"
    non_zero = [d for d in deltas if d != 0.0]
    if not non_zero:
        return None, None, "all_zero_deltas"
    from scipy.stats import wilcoxon

    res = wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not (math.isfinite(stat) and math.isfinite(pval)):
        return None, None, "non_finite_result"
    return stat, pval, "computed"


def _check_comparability(
    task_name: str,
    granularity: Literal["task", "subset"],
    base_prov: dict[str, tuple[str, frozenset[tuple[str, str]]]],
    cand_prov: dict[str, tuple[str, frozenset[tuple[str, str]]]],
) -> str | None:
    """Return an incomparability reason if dataset revisions or task coverage differ."""
    if task_name not in base_prov or task_name not in cand_prov:
        return None
    base_rev, base_cells = base_prov[task_name]
    cand_rev, cand_cells = cand_prov[task_name]
    if base_rev != cand_rev:
        return f"dataset_revision_mismatch: '{base_rev}' vs '{cand_rev}'"
    if granularity == "task" and base_cells != cand_cells:
        return (
            f"coverage_mismatch: baseline has {len(base_cells)} (split, subset) "
            f"cell(s), candidate has {len(cand_cells)}"
        )
    return None


def diff_results(  # noqa: PLR0914
    baseline: ModelResult,
    candidate: ModelResult,
    *,
    granularity: Literal["task", "subset"] = "task",
    tolerance: float = 1e-4,
    allow_incomparable: bool = False,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    settings_drift: Sequence[SettingsDrift] | None = None,
    settings_comparison_status: SettingsComparisonStatus = "not_checked",
) -> RunDiffReport:
    """Compare two :class:`~mteb.results.ModelResult` runs and detect regressions.

    Entries with missing, non-finite, unparsable, or duplicate scores are
    classified as :attr:`DiffStatus.INVALID` rather than ``UNCHANGED``. Entries
    whose ``dataset_revision`` or task-level ``(split, subset)`` coverage differ
    are classified as :attr:`DiffStatus.INCOMPARABLE` unless
    ``allow_incomparable=True``.

    At ``granularity="task"``, a two-sided Wilcoxon signed-rank test is computed
    over raw non-zero paired deltas (including deltas within ``tolerance``) to
    assess overall shift. At ``granularity="subset"``, Wilcoxon is skipped to
    avoid pseudo-replication across correlated task subsets.

    Args:
        baseline: Reference evaluation run.
        candidate: New or experimental evaluation run to compare against ``baseline``.
        granularity: Compare aggregated ``"task"`` scores or per-``"subset"``
            (``(task, split, subset)``) scores.
        tolerance: Minimum absolute score change required to classify a paired
            difference as a regression or improvement. Must be finite and non-negative.
        allow_incomparable: If ``True``, compute deltas even when ``dataset_revision``
            or task-level ``(split, subset)`` coverage differs.
        baseline_label: Optional display label for the baseline run.
        candidate_label: Optional display label for the candidate run.
        settings_drift: Optional pre-computed list of run-settings differences.
        settings_comparison_status: Status of the ``run_settings.jsonl`` comparison.

    Returns:
        A :class:`RunDiffReport` containing per-entry diffs, aggregate delta
        statistics, and task-level Wilcoxon signed-rank test results.

    Raises:
        ValueError: If ``tolerance`` is negative or non-finite, or ``granularity``
            is invalid.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be finite and non-negative, got {tolerance}.")
    if granularity not in {"task", "subset"}:
        raise ValueError(
            f"Unsupported granularity {granularity!r}; expected 'task' or 'subset'."
        )

    from mteb.get_tasks import _TASKS_REGISTRY

    base_map, base_prov = _extract_scores_map(baseline, granularity)
    cand_map, cand_prov = _extract_scores_map(candidate, granularity)
    all_keys = sorted(
        set(base_map) | set(cand_map),
        key=lambda k: (k[0], k[1] or "", k[2] or ""),
    )

    entries: list[TaskDiffEntry] = []
    paired_deltas: list[float] = []

    for key in all_keys:
        task_name, split, subset = key
        task_cls = _TASKS_REGISTRY.get(task_name)
        task_type = str(task_cls.metadata.type) if task_cls is not None else None

        in_base = key in base_map
        in_cand = key in cand_map
        base_score, base_err = base_map.get(key, (None, None))
        cand_score, cand_err = cand_map.get(key, (None, None))

        reason: str | None = None
        delta: float | None = None
        rel_delta: float | None = None

        if not in_base:
            status = DiffStatus.ADDED if cand_err is None else DiffStatus.INVALID
            reason = f"candidate:{cand_err}" if cand_err else None
        elif not in_cand:
            status = DiffStatus.REMOVED if base_err is None else DiffStatus.INVALID
            reason = f"baseline:{base_err}" if base_err else None
        elif base_err is not None or cand_err is not None:
            status = DiffStatus.INVALID
            parts: list[str] = []
            if base_err is not None:
                parts.append(f"baseline:{base_err}")
            if cand_err is not None:
                parts.append(f"candidate:{cand_err}")
            reason = "; ".join(parts)
        else:
            incomp_reason = (
                None
                if allow_incomparable
                else _check_comparability(task_name, granularity, base_prov, cand_prov)
            )
            if incomp_reason is not None:
                status = DiffStatus.INCOMPARABLE
                reason = incomp_reason
            elif base_score is not None and cand_score is not None:
                delta = cand_score - base_score
                paired_deltas.append(delta)
                rel_delta = (delta / abs(base_score)) if base_score != 0.0 else None
                if delta < -tolerance:
                    status = DiffStatus.REGRESSION
                elif delta > tolerance:
                    status = DiffStatus.IMPROVEMENT
                else:
                    status = DiffStatus.UNCHANGED
            else:
                status = DiffStatus.INVALID
                reason = "missing_score"

        entries.append(
            TaskDiffEntry(
                task_name=task_name,
                task_type=task_type,
                split=split,
                subset=subset,
                baseline_score=base_score,
                candidate_score=cand_score,
                delta=delta,
                relative_delta=rel_delta,
                status=status,
                reason=reason,
            )
        )

    n_paired = len(paired_deltas)
    n_zero = sum(1 for d in paired_deltas if d == 0.0)
    n_nonzero = n_paired - n_zero
    mean_delta = float(np.mean(paired_deltas)) if paired_deltas else None
    median_delta = float(np.median(paired_deltas)) if paired_deltas else None
    wilcoxon_stat, wilcoxon_p, wilcoxon_status = _compute_wilcoxon(
        paired_deltas, granularity
    )

    return RunDiffReport(
        baseline_label=baseline_label or _format_run_label(baseline),
        candidate_label=candidate_label or _format_run_label(candidate),
        granularity=granularity,
        tolerance=tolerance,
        entries=entries,
        settings_drift=list(settings_drift) if settings_drift else [],
        settings_comparison_status=settings_comparison_status,
        n_paired=n_paired,
        n_nonzero=n_nonzero,
        n_zero=n_zero,
        mean_delta=mean_delta,
        median_delta=median_delta,
        wilcoxon_statistic=wilcoxon_stat,
        wilcoxon_p_value=wilcoxon_p,
        wilcoxon_status=wilcoxon_status,
    )


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries into dotted field names for drift comparison."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            if not value:
                flat[full_key] = {}
            else:
                flat.update(_flatten_dict(value, full_key))
        else:
            flat[full_key] = value
    return flat


def _index_run_settings_file(
    path: Path, shared_tasks: set[str]
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index flattened ``run_settings.jsonl`` entries by ``(task, split, subset)``."""
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in _read_run_settings_from_file(path):
        for scope, _, settings in _expand_run_settings_entry(entry):
            if scope[0] in shared_tasks:
                indexed[scope] = _flatten_dict(settings)
    return indexed


def _compare_run_settings_dirs(
    baseline_dir: Path | None,
    candidate_dir: Path | None,
    shared_tasks: set[str],
) -> tuple[list[SettingsDrift], SettingsComparisonStatus]:
    """Compare ``run_settings.jsonl`` between two cache directories."""
    base_file = baseline_dir / "run_settings.jsonl" if baseline_dir else None
    cand_file = candidate_dir / "run_settings.jsonl" if candidate_dir else None
    if base_file is None or not base_file.exists():
        if cand_file is None or not cand_file.exists():
            return [], "missing_both"
        return [], "missing_baseline"
    if cand_file is None or not cand_file.exists():
        return [], "missing_candidate"

    base_idx = _index_run_settings_file(base_file, shared_tasks)
    cand_idx = _index_run_settings_file(cand_file, shared_tasks)
    drifts: list[SettingsDrift] = []

    for scope in sorted(set(base_idx) | set(cand_idx)):
        base_fields = base_idx.get(scope, {})
        cand_fields = cand_idx.get(scope, {})
        for field_name in sorted(set(base_fields) | set(cand_fields)):
            b_val = base_fields.get(field_name, _MISSING)
            c_val = cand_fields.get(field_name, _MISSING)
            if b_val != c_val:
                drifts.append(
                    SettingsDrift(
                        task_name=scope[0],
                        split=scope[1],
                        subset=scope[2],
                        field=field_name,
                        baseline_value="<missing>" if b_val is _MISSING else b_val,
                        candidate_value="<missing>" if c_val is _MISSING else c_val,
                    )
                )
    return drifts, "comparable"


def _resolve_single_model_run(
    cache: ResultCache,
    model: str | ModelMeta,
    *,
    tasks: Sequence[str] | Iterable[AbsTask] | None,
    include_remote: bool,
) -> tuple[ModelResult, Path | None]:
    """Load a single run and its cache directory, preferring local over remote on collision."""
    from mteb.cache.result_cache import LoadExperimentEnum
    from mteb.models import ModelMeta as ModelMetaCls

    if isinstance(model, ModelMetaCls):
        paths = cache.get_cache_paths(
            models=[model],
            tasks=tasks,
            require_model_meta=False,
            include_remote=include_remote,
            load_experiments=LoadExperimentEnum.MATCH_KWARGS,
        )
    else:
        paths = cache.get_cache_paths(
            models=[model],
            tasks=tasks,
            require_model_meta=False,
            include_remote=include_remote,
            load_experiments=LoadExperimentEnum.NO_EXPERIMENTS,
        )
    if not paths:
        raise ValueError(f"No cached results found for model {model!r}.")

    # Group by (model_name, revision, experiment_name) and deduplicate same-task
    # local vs remote collisions deterministically (local takes precedence).
    local_root = cache.cache_path / "results"
    grouped: dict[
        tuple[str, str, str | None],
        tuple[ModelMeta | None, dict[str, Path]],
    ] = {}
    for path in paths:
        identity = cache._get_model_name_and_revision_from_path(path.parent)
        if identity is None:
            continue
        key = (identity[0], identity[1], identity[2])
        task_map = grouped.setdefault(key, (identity[3], {}))[1]
        if path.stem not in task_map or local_root in path.parents:
            task_map[path.stem] = path

    if not grouped:
        raise ValueError(f"No cached results found for model {model!r}.")
    if len(grouped) > 1:
        revs = [f"{rev} (exp={exp})" for (_, rev, exp) in sorted(grouped)]
        raise ValueError(
            f"Multiple cached runs matched {model!r}: {revs}. "
            "Pass a ModelMeta with explicit revision/experiment_kwargs to disambiguate."
        )

    (model_name, revision, experiment_name), (model_meta, task_map) = next(
        iter(grouped.items())
    )
    selected_paths = [task_map[name] for name in sorted(task_map)]
    run_dir = next(
        (p.parent for p in selected_paths if local_root in p.parents),
        selected_paths[0].parent,
    )
    return (
        ModelResult(
            model_name=model_name,
            model_revision=revision,
            task_results=[TaskResult.from_disk(p) for p in selected_paths],
            experiment_name=experiment_name,
            model_meta=model_meta,
        ),
        run_dir,
    )


def diff_cache_runs(
    cache: ResultCache,
    baseline_model: str | ModelMeta,
    candidate_model: str | ModelMeta,
    *,
    tasks: Sequence[str] | Iterable[AbsTask] | None = None,
    granularity: Literal["task", "subset"] = "task",
    tolerance: float = 1e-4,
    allow_incomparable: bool = False,
    include_remote: bool = True,
    check_run_settings: bool = True,
) -> RunDiffReport:
    """Compare two cached model runs (revisions, experiments, or models).

    Args:
        cache: The :class:`~mteb.cache.ResultCache` containing the runs.
        baseline_model: Model name or :class:`ModelMeta` identifying the baseline run.
        candidate_model: Model name or :class:`ModelMeta` identifying the candidate run.
        tasks: Optional subset of tasks to compare.
        granularity: ``"task"`` for task-level means or ``"subset"`` for
            ``(task, split, subset)`` granularity.
        tolerance: Minimum absolute score change flagged as regression/improvement.
        allow_incomparable: If ``True``, compute deltas even when ``dataset_revision``
            or task-level ``(split, subset)`` coverage differs.
        include_remote: Whether to include results from the remote cache clone.
        check_run_settings: Compare ``run_settings.jsonl`` between both runs to
            surface encode-parameter or dependency-version drift.

    Returns:
        A :class:`RunDiffReport` with per-task diffs, statistical summary, and
        any detected run-settings drift.
    """
    task_list = (
        cast("Sequence[str] | list[AbsTask]", list(tasks))
        if tasks is not None
        else None
    )
    base_res, base_dir = _resolve_single_model_run(
        cache, baseline_model, tasks=task_list, include_remote=include_remote
    )
    cand_res, cand_dir = _resolve_single_model_run(
        cache, candidate_model, tasks=task_list, include_remote=include_remote
    )

    drifts: list[SettingsDrift] = []
    settings_status: SettingsComparisonStatus = "not_checked"
    if check_run_settings:
        shared_tasks = set(base_res.task_names) & set(cand_res.task_names)
        drifts, settings_status = _compare_run_settings_dirs(
            base_dir, cand_dir, shared_tasks
        )

    return diff_results(
        base_res,
        cand_res,
        granularity=granularity,
        tolerance=tolerance,
        allow_incomparable=allow_incomparable,
        settings_drift=drifts,
        settings_comparison_status=settings_status,
    )


__all__ = [
    "AuditIssue",
    "AuditIssueKind",
    "AuditSeverity",
    "CacheAuditReport",
    "DiffStatus",
    "RunDiffReport",
    "SettingsDrift",
    "TaskDiffEntry",
    "audit_cache",
    "diff_cache_runs",
    "diff_results",
]
