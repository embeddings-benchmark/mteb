import numpy as np
import pytest

from mteb._evaluators.retrieval_metrics import (
    confidence_scores,
    evaluate_abstention,
    nauc,
)


def test_nauc_is_the_same_for_every_order_of_equally_confident_queries():
    """A confidence tie is not a signal, so the order of equally confident queries must not change nAUC.

    With a constant confidence vector every abstention cutoff falls inside the single tied
    group. Before #5613 the retained scores were taken from a suffix of the sorted scores,
    so which queries a cutoff dropped depended on the input order: the same two vectors
    scored +1.0 when the queries retrieving the relevant document came first and
    -1.0000000000000002 when they came last, even though a constant confidence carries no
    information and the abstention curve has to be flat.
    """
    confidence = np.ones(4)
    metrics = np.array([0.0, 0.0, 1.0, 1.0])

    assert nauc(confidence, metrics) == 0.0
    assert nauc(confidence, metrics[::-1]) == 0.0


@pytest.mark.parametrize(("size", "value"), [(7, 0.9), (3, 0.1)])
def test_nauc_is_undefined_for_constant_metrics(size: int, value: float) -> None:
    confidence = np.arange(size, dtype=float)
    metrics = np.full(size, value)

    assert np.isnan(nauc(confidence, metrics))


def test_nauc_is_zero_for_flat_confidence_on_a_grid_starting_above_zero() -> None:
    confidence = np.ones(4)
    metrics = np.array([0.0, 0.0, 1.0, 1.0])
    abstention_rates = np.array([0.25, 0.5])

    assert nauc(confidence, metrics, abstention_rates) == 0.0


def test_nauc_is_undefined_for_metrics_differing_only_by_rounding() -> None:
    confidence = np.arange(3, dtype=float)
    metrics = np.array([0.3, 0.1 + 0.2, 0.3])

    assert np.isnan(nauc(confidence, metrics))


def test_nauc_is_undefined_for_a_grid_that_never_drops_a_query() -> None:
    confidence = np.array([1.0, 2.0, 3.0])
    metrics = np.array([0.3, 0.2, 0.1])
    abstention_rates = np.array([0.0, 0.1])

    assert np.isnan(nauc(confidence, metrics, abstention_rates))


@pytest.mark.parametrize(
    ("confidence", "metrics"),
    [
        (np.array([np.nan, 0.1, 0.2, 0.3]), np.array([1.0, 0.0, 0.0, 1.0])),
        (np.array([0.1, np.nan, 0.2, 0.3]), np.array([0.0, 1.0, 0.0, 1.0])),
        (np.array([np.nan, np.nan, np.nan]), np.array([0.0, 1.0, 0.5])),
        (np.array([0.1, 0.2, 0.3, 0.4]), np.array([np.nan, 0.0, 0.0, 1.0])),
    ],
    ids=["nan-first", "nan-middle", "all-nan-conf", "nan-metric"],
)
def test_nauc_is_undefined_when_inputs_contain_nan(
    confidence: np.ndarray, metrics: np.ndarray
) -> None:
    """NaN confidence must not be sorted to the top as the most confident query."""
    assert np.isnan(nauc(confidence, metrics))


@pytest.mark.parametrize(
    "sim_scores",
    [
        [float("nan"), 0.5, 0.2],
        [0.5, float("nan"), 0.2],
        [0.5, 0.2, float("nan")],
    ],
    ids=["nan-first", "nan-middle", "nan-last"],
)
def test_confidence_scores_returns_nan_for_nan_input_regardless_of_order(
    sim_scores: list[float],
) -> None:
    """Python's sorted() depends on NaN position, so any NaN must yield NaN for every stat."""
    scores = confidence_scores(sim_scores)
    assert np.isnan(scores["max"])
    assert np.isnan(scores["std"])
    assert np.isnan(scores["diff1"])


def test_evaluate_abstention_handles_empty_results_and_nan_scores() -> None:
    assert evaluate_abstention({}, {}) == {}

    results = {
        "q1": {"d1": float("nan"), "d2": 0.5},
        "q2": {"d1": 0.1, "d2": 0.2},
        "q3": {"d1": 0.4, "d2": 0.3},
    }
    naucs = evaluate_abstention(results, {"NDCG@1": [1.0, 0.0, 0.5]})
    assert set(naucs) == {"nAUC_NDCG@1_max", "nAUC_NDCG@1_std", "nAUC_NDCG@1_diff1"}
    assert all(np.isnan(value) for value in naucs.values())
