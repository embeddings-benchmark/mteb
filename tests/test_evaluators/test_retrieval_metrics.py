import numpy as np
import pytest

from mteb._evaluators.retrieval_metrics import (
    calculate_retrieval_scores,
    evaluate_abstention,
    nauc,
)


def test_retrieval_keeps_mrr_naucs_separate() -> None:
    # The more confident query finds a relevant document first but misses another.
    qrels = {"q1": {"a": 1, "c": 1}, "q2": {"b": 1}}
    results = {"q1": {"a": 0.9, "b": 0.1}, "q2": {"a": 0.5, "b": 0.4}}

    scores = calculate_retrieval_scores(results, qrels, [1, 2])

    assert scores.naucs_mrr == pytest.approx(
        {
            f"nAUC_MRR@{k}_{confidence}": 1.0
            for k in (1, 2)
            for confidence in ("max", "std", "diff1")
        }
    )
    assert scores.naucs["nAUC_Recall@2_max"] == pytest.approx(-1.0)
    assert not scores.naucs.keys() & scores.naucs_mrr.keys()


def test_evaluate_abstention_keeps_confidence_functions_separate() -> None:
    # The maxima tie, but the standard deviation and top-two gap rank the queries oppositely.
    results = {
        "q1": {"a": 1.0, "b": 1.0, "c": 0.0},
        "q2": {"a": 1.0, "b": 0.8, "c": 0.8},
    }
    scores = evaluate_abstention(results, {"flat": [1.0, 1.0], "hit": [1.0, 0.0]})

    for name in ("max", "std", "diff1"):
        assert np.isnan(scores[f"nAUC_flat_{name}"])
    assert scores["nAUC_hit_max"] == pytest.approx(0.0)
    assert scores["nAUC_hit_std"] == pytest.approx(1.0)
    assert scores["nAUC_hit_diff1"] == pytest.approx(-1.0)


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


def test_nauc_is_undefined_for_nan_inputs() -> None:
    scores = np.array([np.nan, 0.1, 0.2, 0.3])
    metrics = np.array([1.0, 0.0, 0.0, 1.0])
    assert np.isnan(nauc(scores, metrics))
    assert np.isnan(nauc(metrics, scores))
