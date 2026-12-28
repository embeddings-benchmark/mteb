from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

_BOOTSTRAP_CHUNK_SIZE = 200


def validate_uncertainty_params(
    *,
    n_bootstrap: int | None = None,
    confidence_level: float = 0.95,
) -> None:
    """Validate uncertainty estimation parameters.

    Args:
        n_bootstrap: Number of bootstrap resamples (must be >= 2 when provided).
        confidence_level: Two-sided confidence interval level strictly in (0, 1).

    Raises:
        ValueError: If `n_bootstrap < 2` or `confidence_level` is not in (0, 1).
    """
    if n_bootstrap is not None and (isinstance(n_bootstrap, bool) or n_bootstrap < 2):
        raise ValueError(
            f"uncertainty_n_bootstrap must be an integer >= 2, got {n_bootstrap!r}."
        )
    if (
        isinstance(confidence_level, bool)
        or not math.isfinite(confidence_level)
        or not (0.0 < confidence_level < 1.0)
    ):
        raise ValueError(
            f"uncertainty_confidence_level must be strictly between 0 and 1, got {confidence_level!r}."
        )


def _student_t_critical(df: int, confidence_level: float) -> float:
    """Return the two-sided Student-t critical value for `df` degrees of freedom."""
    from scipy.stats import t

    return float(t.ppf((1.0 + confidence_level) / 2.0, df=df))


def _summarize_sample_values(
    values: Sequence[float],
    *,
    confidence_level: float = 0.95,
    include_std: bool = True,
) -> dict[str, float]:
    """Compute std, standard error, and Student-t CI from repeated experiment scores."""
    finite = [
        float(v)
        for v in values
        if v is not None
        and isinstance(v, (int, float, np.number))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
    ]
    n = len(finite)
    if n == 0:
        return {}
    if n == 1:
        val = finite[0]
        summary: dict[str, float] = {
            "stderr": 0.0,
            "ci_low": val,
            "ci_high": val,
        }
        if include_std:
            summary["std"] = 0.0
        return summary

    arr = np.asarray(finite, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    stderr = std / math.sqrt(n)
    half_width = _student_t_critical(n - 1, confidence_level) * stderr
    summary = {
        "stderr": stderr,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }
    if include_std:
        summary["std"] = std
    return summary


def summarize_experiment_uncertainty(
    scores_per_experiment: Sequence[Mapping[str, Any]],
    *,
    confidence_level: float = 0.95,
    include_std: bool = True,
) -> dict[str, float]:
    """Compute across-experiment uncertainty statistics for multi-experiment tasks.

    For each numeric metric present across `scores_per_experiment`, computes sample
    standard deviation (`{metric}_std`, if `include_std=True`), standard error of the
    mean (`{metric}_stderr`), and a two-sided Student-t confidence interval
    (`{metric}_ci_low`, `{metric}_ci_high`).

    Args:
        scores_per_experiment: Per-experiment metric dictionaries.
        confidence_level: Two-sided confidence level strictly in (0, 1).
        include_std: Whether to include `{metric}_std` alongside stderr and CI bounds.

    Returns:
        Dictionary mapping `{metric}_{stat}` keys to Python floats.
    """
    validate_uncertainty_params(confidence_level=confidence_level)
    if not scores_per_experiment:
        return {}

    uncertainty: dict[str, float] = {}
    for metric_name in scores_per_experiment[0]:
        values = [
            exp[metric_name] for exp in scores_per_experiment if metric_name in exp
        ]
        summary = _summarize_sample_values(
            values,
            confidence_level=confidence_level,
            include_std=include_std,
        )
        for stat_name, stat_value in summary.items():
            uncertainty[f"{metric_name}_{stat_name}"] = stat_value
    return uncertainty


def summarize_metric_samples(
    samples_by_metric: Mapping[str, Sequence[float]],
    *,
    confidence_level: float = 0.95,
    include_std: bool = True,
) -> dict[str, float]:
    """Compute across-experiment uncertainty statistics from metric -> score lists.

    Args:
        samples_by_metric: Mapping from metric name to a sequence of per-experiment scores.
        confidence_level: Two-sided confidence level strictly in (0, 1).
        include_std: Whether to include `{metric}_std` alongside stderr and CI bounds.

    Returns:
        Dictionary mapping `{metric}_{stat}` keys to Python floats.
    """
    validate_uncertainty_params(confidence_level=confidence_level)
    uncertainty: dict[str, float] = {}
    for metric_name, values in samples_by_metric.items():
        summary = _summarize_sample_values(
            values,
            confidence_level=confidence_level,
            include_std=include_std,
        )
        for stat_name, stat_value in summary.items():
            uncertainty[f"{metric_name}_{stat_name}"] = stat_value
    return uncertainty


def _summarize_bootstrap_replicates(
    replicates: NDArray[np.float64] | Sequence[float],
    *,
    confidence_level: float,
    point_estimate: float | None = None,
) -> dict[str, float]:
    """Summarize finite bootstrap replicates into stderr and percentile CI."""
    arr = np.asarray(replicates, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size >= 2:
        alpha = (1.0 - confidence_level) / 2.0
        return {
            "stderr": float(np.std(arr, ddof=1)),
            "ci_low": float(np.quantile(arr, alpha)),
            "ci_high": float(np.quantile(arr, 1.0 - alpha)),
        }
    if arr.size == 1:
        val = float(arr[0])
        return {"stderr": 0.0, "ci_low": val, "ci_high": val}
    if point_estimate is not None and math.isfinite(point_estimate):
        val = float(point_estimate)
        return {"stderr": 0.0, "ci_low": val, "ci_high": val}
    return {}


def bootstrap_uncertainty(
    metric_fn: Callable[[NDArray[np.intp]], Mapping[str, float]],
    n_samples: int,
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    point_estimates: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Estimate standard errors and percentile CIs via nonparametric pairs bootstrap.

    Uses an isolated `numpy.random.Generator` seeded with `seed` so global and task
    RNG states are unaffected.

    Args:
        metric_fn: Callable taking a resampled index array of shape `(n_samples,)` and
            returning a mapping of metric names to float scores (may return an empty
            mapping to skip a degenerate resample, e.g. single-class draw).
        n_samples: Number of evaluation samples to resample from.
        n_bootstrap: Number of bootstrap replicates (>= 2).
        confidence_level: Two-sided confidence level strictly in (0, 1).
        seed: Random seed for reproducible bootstrap sampling.
        point_estimates: Optional fallback point estimates used when `n_samples < 2`
            or all bootstrap resamples are degenerate.

    Returns:
        Dictionary mapping `{metric}_stderr`, `{metric}_ci_low`, and `{metric}_ci_high`
        to Python floats.
    """
    validate_uncertainty_params(
        n_bootstrap=n_bootstrap, confidence_level=confidence_level
    )
    if n_samples < 2:
        if not point_estimates:
            return {}
        uncertainty: dict[str, float] = {}
        for metric_name, val in point_estimates.items():
            if math.isfinite(val):
                fval = float(val)
                uncertainty[f"{metric_name}_stderr"] = 0.0
                uncertainty[f"{metric_name}_ci_low"] = fval
                uncertainty[f"{metric_name}_ci_high"] = fval
        return uncertainty

    rng = np.random.default_rng(seed)
    replicates_by_metric: dict[str, list[float]] = {}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_samples, size=n_samples)
        res = metric_fn(indices)
        for metric_name, val in res.items():
            replicates_by_metric.setdefault(metric_name, []).append(float(val))

    metric_names = (
        list(point_estimates)
        if point_estimates is not None
        else list(replicates_by_metric)
    )
    uncertainty = {}
    for metric_name in metric_names:
        summary = _summarize_bootstrap_replicates(
            replicates_by_metric.get(metric_name, ()),
            confidence_level=confidence_level,
            point_estimate=(
                point_estimates.get(metric_name)
                if point_estimates is not None
                else None
            ),
        )
        for stat_name, stat_value in summary.items():
            uncertainty[f"{metric_name}_{stat_name}"] = stat_value
    return uncertainty


def bootstrap_mean_uncertainty(
    indicators_by_metric: Mapping[str, Sequence[float | bool]],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Vectorized nonparametric bootstrap for per-sample mean metrics (e.g. accuracy).

    All metric sequences must share the same length `n_samples` and are resampled with
    shared bootstrap indices per replicate.

    Args:
        indicators_by_metric: Mapping of metric name to per-sample numeric/bool values.
        n_bootstrap: Number of bootstrap replicates (>= 2).
        confidence_level: Two-sided confidence level strictly in (0, 1).
        seed: Random seed for reproducible bootstrap sampling.

    Returns:
        Dictionary mapping `{metric}_stderr`, `{metric}_ci_low`, and `{metric}_ci_high`
        to Python floats.
    """
    validate_uncertainty_params(
        n_bootstrap=n_bootstrap, confidence_level=confidence_level
    )
    if not indicators_by_metric:
        return {}

    arrays = {
        name: np.asarray(vals, dtype=np.float64)
        for name, vals in indicators_by_metric.items()
    }
    lengths = {arr.shape[0] for arr in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(
            f"All metric indicator sequences must have equal length, got {sorted(lengths)}."
        )
    n_samples = next(iter(lengths))
    if n_samples == 0:
        return {}
    if n_samples == 1:
        uncertainty: dict[str, float] = {}
        for name, arr in arrays.items():
            val = float(arr[0])
            if math.isfinite(val):
                uncertainty[f"{name}_stderr"] = 0.0
                uncertainty[f"{name}_ci_low"] = val
                uncertainty[f"{name}_ci_high"] = val
        return uncertainty

    rng = np.random.default_rng(seed)
    replicates: dict[str, list[NDArray[np.float64]]] = {name: [] for name in arrays}
    remaining = n_bootstrap
    while remaining > 0:
        batch = min(_BOOTSTRAP_CHUNK_SIZE, remaining)
        idx = rng.integers(0, n_samples, size=(batch, n_samples))
        for name, arr in arrays.items():
            replicates[name].append(arr[idx].mean(axis=1))
        remaining -= batch

    uncertainty = {}
    for name, chunks in replicates.items():
        all_reps = np.concatenate(chunks)
        summary = _summarize_bootstrap_replicates(
            all_reps,
            confidence_level=confidence_level,
            point_estimate=float(np.mean(arrays[name])),
        )
        for stat_name, stat_value in summary.items():
            uncertainty[f"{name}_{stat_name}"] = stat_value
    return uncertainty


def _batch_pearson(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute row-wise Pearson correlation for 2D arrays of shape `(batch, n)`."""
    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = y - y.mean(axis=1, keepdims=True)
    num = np.sum(x_centered * y_centered, axis=1)
    denom = np.sqrt(
        np.sum(x_centered * x_centered, axis=1)
        * np.sum(y_centered * y_centered, axis=1)
    )
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0)
    return out


def _fallback_correlation_uncertainty(
    prefixes: Sequence[str], point_estimates: Mapping[str, float] | None
) -> dict[str, float]:
    if not point_estimates:
        return {}
    uncertainty: dict[str, float] = {}
    for prefix in prefixes:
        for corr_name in ("pearson", "spearman"):
            key = f"{prefix}_{corr_name}" if prefix else corr_name
            val = point_estimates.get(key)
            if val is not None and math.isfinite(val):
                fval = float(val)
                uncertainty[f"{key}_stderr"] = 0.0
                uncertainty[f"{key}_ci_low"] = fval
                uncertainty[f"{key}_ci_high"] = fval
    return uncertainty


def bootstrap_correlation_uncertainty(
    gold_scores: Sequence[float],
    predicted_by_prefix: Mapping[str, Sequence[float]],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    point_estimates: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Vectorized nonparametric pairs bootstrap for Pearson and Spearman correlations.

    Args:
        gold_scores: Ground-truth continuous scores of length `n`.
        predicted_by_prefix: Mapping from metric prefix (e.g. `"cosine"`, `"manhattan"`,
            or `""` for unprefixed `"pearson"` / `"spearman"`) to predicted scores of
            length `n`.
        n_bootstrap: Number of bootstrap replicates (>= 2).
        confidence_level: Two-sided confidence level strictly in (0, 1).
        seed: Random seed for reproducible bootstrap sampling.
        point_estimates: Optional fallback point estimates keyed by metric name.

    Returns:
        Dictionary mapping `{metric}_stderr`, `{metric}_ci_low`, and `{metric}_ci_high`
        to Python floats.
    """
    from scipy.stats import rankdata

    validate_uncertainty_params(
        n_bootstrap=n_bootstrap, confidence_level=confidence_level
    )
    gold = np.asarray(gold_scores, dtype=np.float64)
    if gold.shape[0] < 2:
        return _fallback_correlation_uncertainty(
            list(predicted_by_prefix), point_estimates
        )

    preds = {
        prefix: np.asarray(vals, dtype=np.float64)
        for prefix, vals in predicted_by_prefix.items()
    }
    replicates: dict[str, list[NDArray[np.float64]]] = {
        (f"{prefix}_{corr_name}" if prefix else corr_name): []
        for prefix in preds
        for corr_name in ("pearson", "spearman")
    }

    rng = np.random.default_rng(seed)
    remaining = n_bootstrap
    while remaining > 0:
        batch = min(_BOOTSTRAP_CHUNK_SIZE, remaining)
        idx = rng.integers(0, gold.shape[0], size=(batch, gold.shape[0]))
        gold_boot = gold[idx]
        gold_ranks = rankdata(gold_boot, axis=1)
        for prefix, pred_arr in preds.items():
            pred_boot = pred_arr[idx]
            p_key = f"{prefix}_pearson" if prefix else "pearson"
            s_key = f"{prefix}_spearman" if prefix else "spearman"
            replicates[p_key].append(_batch_pearson(gold_boot, pred_boot))
            replicates[s_key].append(
                _batch_pearson(gold_ranks, rankdata(pred_boot, axis=1))
            )
        remaining -= batch

    uncertainty: dict[str, float] = {}
    for metric_name, chunks in replicates.items():
        summary = _summarize_bootstrap_replicates(
            np.concatenate(chunks),
            confidence_level=confidence_level,
            point_estimate=(
                point_estimates.get(metric_name)
                if point_estimates is not None
                else None
            ),
        )
        for stat_name, stat_value in summary.items():
            uncertainty[f"{metric_name}_{stat_name}"] = stat_value
    return uncertainty
