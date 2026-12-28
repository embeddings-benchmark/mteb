from __future__ import annotations

import json
import math
import random
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr, t
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import mteb
from mteb._evaluators.pair_classification_evaluator import (
    PairClassificationDistances,
)
from mteb.abstasks._uncertainty import (
    bootstrap_correlation_uncertainty,
    bootstrap_mean_uncertainty,
    bootstrap_uncertainty,
    summarize_experiment_uncertainty,
    summarize_metric_samples,
    validate_uncertainty_params,
)
from mteb.abstasks.abstask import AbsTask
from mteb.abstasks.text.bitext_mining import AbsTaskBitextMining
from mteb.mocks.mock_tasks import (
    MockBitextMiningTask,
    MockClassificationTask,
    MockImageTextPairClassificationTask,
    MockMultilabelClassification,
    MockMultilingualClusteringFastTask,
    MockMultilingualParallelBitextMiningTask,
    MockPairClassificationTask,
    MockRegressionTask,
    MockSTSTask,
)

if TYPE_CHECKING:
    from pathlib import Path

_UNCERTAINTY_SUFFIXES = ("_std", "_stderr", "_ci_low", "_ci_high")


@pytest.mark.parametrize("bad_n", [0, 1, -10, True])
def test_validate_uncertainty_params_rejects_invalid_n_bootstrap(
    bad_n: int | bool,
) -> None:
    with pytest.raises(ValueError, match="uncertainty_n_bootstrap"):
        validate_uncertainty_params(n_bootstrap=bad_n)


@pytest.mark.parametrize(
    "bad_cl", [0.0, 1.0, -0.5, 1.2, float("nan"), float("inf"), True]
)
def test_validate_uncertainty_params_rejects_invalid_confidence_level(
    bad_cl: float | bool,
) -> None:
    with pytest.raises(ValueError, match="uncertainty_confidence_level"):
        validate_uncertainty_params(confidence_level=bad_cl)


def test_task_init_validates_uncertainty_params() -> None:
    with pytest.raises(ValueError, match="uncertainty_n_bootstrap"):
        MockSTSTask(compute_uncertainty=True, uncertainty_n_bootstrap=1)
    with pytest.raises(ValueError, match="uncertainty_confidence_level"):
        MockSTSTask(compute_uncertainty=True, uncertainty_confidence_level=1.0)


def test_summarize_experiment_uncertainty_matches_student_t() -> None:
    scores = [
        {"accuracy": 0.70, "ap": None},
        {"accuracy": 0.80, "ap": None},
        {"accuracy": 0.75, "ap": None},
        {"accuracy": 0.85, "ap": None},
    ]
    res = summarize_experiment_uncertainty(scores, confidence_level=0.95)
    vals = np.array([0.70, 0.80, 0.75, 0.85], dtype=np.float64)
    expected_std = float(np.std(vals, ddof=1))
    expected_stderr = expected_std / math.sqrt(len(vals))
    half = float(t.ppf(0.975, df=len(vals) - 1)) * expected_stderr

    assert res["accuracy_std"] == pytest.approx(expected_std)
    assert res["accuracy_stderr"] == pytest.approx(expected_stderr)
    assert res["accuracy_ci_low"] == pytest.approx(float(vals.mean()) - half)
    assert res["accuracy_ci_high"] == pytest.approx(float(vals.mean()) + half)
    assert not any(k.startswith("ap_") for k in res)


def test_summarize_experiment_uncertainty_single_experiment() -> None:
    res = summarize_experiment_uncertainty([{"f1": 0.62}])
    assert res == {
        "f1_std": 0.0,
        "f1_stderr": 0.0,
        "f1_ci_low": 0.62,
        "f1_ci_high": 0.62,
    }


def test_summarize_metric_samples_without_std() -> None:
    res = summarize_metric_samples({"v_measure": [0.4, 0.6, 0.5]}, include_std=False)
    assert "v_measure_std" not in res
    assert res["v_measure_stderr"] > 0.0
    assert res["v_measure_ci_low"] < 0.5 < res["v_measure_ci_high"]


def test_bootstrap_correlation_matches_scipy_on_same_draws() -> None:
    rng_data = np.random.default_rng(7)
    gold = rng_data.uniform(0, 1, size=30).tolist()
    pred = (np.asarray(gold) + rng_data.normal(0, 0.25, size=30)).tolist()

    # Use > chunk size to verify chunked batching produces identical draws
    n_bootstrap = 250
    seed = 123
    fast = bootstrap_correlation_uncertainty(
        gold,
        {"cosine": pred},
        n_bootstrap=n_bootstrap,
        confidence_level=0.90,
        seed=seed,
    )

    rng_ref = np.random.default_rng(seed)
    gold_arr = np.asarray(gold)
    pred_arr = np.asarray(pred)
    p_reps = []
    s_reps = []
    remaining = n_bootstrap
    while remaining > 0:
        batch = min(200, remaining)
        idx = rng_ref.integers(0, len(gold), size=(batch, len(gold)))
        for row in idx:
            p_reps.append(float(pearsonr(gold_arr[row], pred_arr[row])[0]))
            s_reps.append(float(spearmanr(gold_arr[row], pred_arr[row])[0]))
        remaining -= batch

    for name, reps in [("cosine_pearson", p_reps), ("cosine_spearman", s_reps)]:
        arr = np.asarray(reps, dtype=np.float64)
        assert fast[f"{name}_stderr"] == pytest.approx(
            float(np.std(arr, ddof=1)), abs=1e-12
        )
        assert fast[f"{name}_ci_low"] == pytest.approx(
            float(np.quantile(arr, 0.05)), abs=1e-12
        )
        assert fast[f"{name}_ci_high"] == pytest.approx(
            float(np.quantile(arr, 0.95)), abs=1e-12
        )


def test_bootstrap_correlation_handles_small_and_constant_inputs() -> None:
    # n < 2 falls back to zero stderr and point estimate bounds
    tiny = bootstrap_correlation_uncertainty(
        [1.0],
        {"cosine": [0.5]},
        n_bootstrap=20,
        point_estimates={"cosine_pearson": 1.0, "cosine_spearman": 1.0},
    )
    assert tiny == {
        "cosine_pearson_stderr": 0.0,
        "cosine_pearson_ci_low": 1.0,
        "cosine_pearson_ci_high": 1.0,
        "cosine_spearman_stderr": 0.0,
        "cosine_spearman_ci_low": 1.0,
        "cosine_spearman_ci_high": 1.0,
    }

    # Constant predictions yield all-NaN correlations; fallback gracefully without crashing
    const = bootstrap_correlation_uncertainty(
        [0.0, 1.0, 2.0, 3.0],
        {"cosine": [0.5, 0.5, 0.5, 0.5]},
        n_bootstrap=20,
        point_estimates={
            "cosine_pearson": float("nan"),
            "cosine_spearman": float("nan"),
        },
    )
    assert const == {}


def test_bootstrap_mean_uncertainty_validation_and_edge_cases() -> None:
    assert bootstrap_mean_uncertainty({}) == {}
    assert bootstrap_mean_uncertainty({"acc": []}) == {}
    assert bootstrap_mean_uncertainty({"acc": [1.0]}) == {
        "acc_stderr": 0.0,
        "acc_ci_low": 1.0,
        "acc_ci_high": 1.0,
    }
    with pytest.raises(ValueError, match="equal length"):
        bootstrap_mean_uncertainty({"a": [0, 1], "b": [0, 1, 1]})


def test_bootstrap_uncertainty_does_not_mutate_task_or_stdlib_rng() -> None:
    task = MockSTSTask(seed=999)
    stdlib_state = random.getstate()
    task_rng_state = task.rng_state.getstate()
    task_np_state = task.np_rng.bit_generator.state

    bootstrap_uncertainty(
        lambda idx: {"m": float(idx.mean())},
        n_samples=10,
        n_bootstrap=50,
        seed=42,
    )
    assert random.getstate() == stdlib_state
    assert task.rng_state.getstate() == task_rng_state
    assert task.np_rng.bit_generator.state == task_np_state


@pytest.mark.parametrize(
    ("labels", "preds"),
    [
        ([0, 1, 2, 3, 4], [0, 2, 2, 3, 1]),
        ([0, 0, 2, 2, 1, 1], [0, 1, 2, 2, 0, 1]),
        ([1, 1, 1, 3], [0, 1, 2, 3]),
        ([-1, 0, 1, -1], [-1, 1, 1, 0]),
    ],
)
def test_bitext_weighted_multiclass_metrics_matches_sklearn(
    labels: list[int], preds: list[int]
) -> None:
    fast = AbsTaskBitextMining._weighted_multiclass_metrics(
        np.asarray(labels, dtype=np.intp), np.asarray(preds, dtype=np.intp)
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    assert fast["precision"] == pytest.approx(float(precision))
    assert fast["recall"] == pytest.approx(float(recall))
    assert fast["f1"] == pytest.approx(float(f1))
    assert fast["accuracy"] == pytest.approx(float(accuracy_score(labels, preds)))


@pytest.mark.parametrize(
    ("task_cls", "expect_std"),
    [
        (MockClassificationTask, True),
        (MockRegressionTask, True),
        (MockMultilabelClassification, True),
        (MockMultilingualClusteringFastTask, True),
        (MockSTSTask, False),
        (MockPairClassificationTask, False),
        (MockBitextMiningTask, False),
        (MockMultilingualParallelBitextMiningTask, False),
    ],
)
def test_non_retrieval_tasks_opt_in_uncertainty_end_to_end(
    task_cls: type[AbsTask],
    expect_std: bool,
    tmp_path: Path,
) -> None:
    model = mteb.get_model("mteb/baseline-random-encoder")

    baseline_task = task_cls()
    baseline_res = mteb.evaluate(model, baseline_task, cache=None)[0]

    uncertain_task = task_cls(
        compute_uncertainty=True,
        uncertainty_n_bootstrap=50,
        uncertainty_confidence_level=0.90,
    )
    uncertain_res = mteb.evaluate(model, uncertain_task, cache=None)[0]

    # Serialization roundtrip through TaskResult.to_disk must succeed
    out_file = tmp_path / f"{uncertain_task.metadata.name}.json"
    uncertain_res.to_disk(out_file)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["task_name"] == uncertain_task.metadata.name

    for split, baseline_entries in baseline_res.scores.items():
        uncertain_entries = uncertain_res.scores[split]
        for base_scores, unc_scores in zip(
            baseline_entries, uncertain_entries, strict=True
        ):
            # Default behavior emits no stderr/ci keys and no main_score_* uncertainty keys
            assert not any(
                k.endswith(("_stderr", "_ci_low", "_ci_high")) for k in base_scores
            )
            assert "main_score_std" not in base_scores

            # Point estimates are identical when compute_uncertainty=True
            assert unc_scores["main_score"] == pytest.approx(base_scores["main_score"])

            main_name = uncertain_task.metadata.main_score
            for suffix in ("_stderr", "_ci_low", "_ci_high"):
                assert f"{main_name}{suffix}" in unc_scores
                assert f"main_score{suffix}" in unc_scores
                assert unc_scores[f"main_score{suffix}"] == pytest.approx(
                    unc_scores[f"{main_name}{suffix}"]
                )
                assert isinstance(unc_scores[f"main_score{suffix}"], float)
                assert math.isfinite(unc_scores[f"main_score{suffix}"])

            assert unc_scores["main_score_stderr"] >= 0.0
            assert unc_scores["main_score_ci_low"] <= unc_scores["main_score_ci_high"]

            if expect_std:
                assert f"{main_name}_std" in unc_scores
                assert "main_score_std" in unc_scores
                assert unc_scores["main_score_std"] == pytest.approx(
                    unc_scores[f"{main_name}_std"]
                )
                assert unc_scores["main_score_std"] >= 0.0

    # Re-evaluating with the same seed is deterministic
    uncertain_res_2 = mteb.evaluate(model, uncertain_task, cache=None)[0]
    assert uncertain_res.scores == uncertain_res_2.scores


def test_sts_uncertainty_with_and_without_model_similarity_scores() -> None:
    task = MockSTSTask(compute_uncertainty=True, uncertainty_n_bootstrap=40)
    normalized = [0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.4, 0.8]
    cosine = [0.15, 0.28, 0.52, 0.65, 0.88, 0.25, 0.45, 0.75]
    manhattan = [-0.8, -0.6, -0.5, -0.3, -0.1, -0.7, -0.4, -0.2]
    euclidean = [-0.9, -0.7, -0.45, -0.35, -0.12, -0.75, -0.5, -0.18]

    scores_no_sim = cast(
        "dict[str, float]",
        task._calculate_scores(
            {
                "similarity_scores": None,
                "cosine_scores": cosine,
                "manhattan_distances": manhattan,
                "euclidean_distances": euclidean,
            },
            normalized,
        ),
    )
    for corr in ("pearson", "spearman"):
        for suffix in ("_stderr", "_ci_low", "_ci_high"):
            assert (
                scores_no_sim[f"{corr}{suffix}"]
                == scores_no_sim[f"cosine_{corr}{suffix}"]
            )

    scores_with_sim = cast(
        "dict[str, float]",
        task._calculate_scores(
            {
                "similarity_scores": [0.1, 0.4, 0.5, 0.6, 0.95, 0.2, 0.35, 0.82],
                "cosine_scores": cosine,
                "manhattan_distances": manhattan,
                "euclidean_distances": euclidean,
            },
            normalized,
        ),
    )
    for metric in (
        "pearson",
        "spearman",
        "cosine_pearson",
        "cosine_spearman",
        "manhattan_pearson",
        "manhattan_spearman",
        "euclidean_pearson",
        "euclidean_spearman",
    ):
        assert scores_with_sim[f"{metric}_stderr"] >= 0.0
        assert (
            scores_with_sim[f"{metric}_ci_low"] <= scores_with_sim[f"{metric}_ci_high"]
        )


def test_image_text_pair_classification_uncertainty() -> None:
    task = MockImageTextPairClassificationTask(
        compute_uncertainty=True, uncertainty_n_bootstrap=60
    )
    # 6 samples, 2x2 score matrices: 4 fully correct, 2 incorrect
    correct = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
    wrong = torch.tensor([[0.1, 0.9], [0.9, 0.1]])
    metrics = cast(
        "dict[str, float]",
        task._compute_metrics([correct, wrong, correct, correct, wrong, correct], 2, 2),
    )

    assert metrics["accuracy"] == pytest.approx(4 / 6)
    for metric in ("image_acc", "text_acc", "accuracy"):
        assert metrics[f"{metric}_stderr"] > 0.0
        assert 0.0 <= metrics[f"{metric}_ci_low"] <= metrics[f"{metric}_ci_high"] <= 1.0


def test_pair_classification_uncertainty_skips_degenerate_single_class_draws() -> None:
    task = MockPairClassificationTask(
        compute_uncertainty=True, uncertainty_n_bootstrap=40
    )
    # Small imbalanced set where some bootstrap draws will contain only class 0
    scores = [0.9, 0.8, 0.2, 0.1, 0.05]
    sim_scores: PairClassificationDistances = {
        "similarity_scores": scores,
        "cosine_scores": scores,
        "manhattan_distances": [-s for s in scores],
        "euclidean_distances": [-s for s in scores],
        "dot_scores": scores,
    }
    res = task._compute_metrics(sim_scores, [1, 0, 0, 0, 0])
    assert math.isfinite(res["cosine_ap_stderr"])
    assert res["cosine_ap_stderr"] >= 0.0
    assert res["cosine_ap_ci_low"] <= res["cosine_ap_ci_high"]
