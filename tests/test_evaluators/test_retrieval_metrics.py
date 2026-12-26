import numpy as np
import pytest

from mteb._evaluators.retrieval_metrics import nauc, paired_accuracy


def test_paired_accuracy_preserves_underscores_in_pair_ids() -> None:
    """A failed pair must count even when its ID extends another pair's ID."""
    scores = {
        "item_q1": {"recall_1": 1.0},
        "item_q2": {"recall_1": 1.0},
        "item_blue_q1": {"recall_1": 1.0},
        "item_blue_q2": {"recall_1": 0.0},
    }
    qrels = {query_id: {"doc": 1} for query_id in scores}

    assert paired_accuracy(qrels, {}, scores) == 0.5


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
