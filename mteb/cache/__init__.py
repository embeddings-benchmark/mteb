"""MTEB Result Cache Module.

This module provides functionality for caching and managing MTEB evaluation results locally,
with support for syncing with the remote results repository on GitHub.
"""

from mteb.cache.diagnostics import (
    AuditIssue,
    AuditIssueKind,
    AuditSeverity,
    CacheAuditReport,
    DiffStatus,
    RunDiffReport,
    SettingsDrift,
    TaskDiffEntry,
    audit_cache,
    diff_cache_runs,
    diff_results,
)
from mteb.cache.result_cache import LoadExperimentEnum, ResultCache

__all__ = [
    "AuditIssue",
    "AuditIssueKind",
    "AuditSeverity",
    "CacheAuditReport",
    "DiffStatus",
    "LoadExperimentEnum",
    "ResultCache",
    "RunDiffReport",
    "SettingsDrift",
    "TaskDiffEntry",
    "audit_cache",
    "diff_cache_runs",
    "diff_results",
]
