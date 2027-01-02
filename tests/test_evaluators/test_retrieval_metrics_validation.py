import pytest

from mteb._evaluators.retrieval_metrics import hole, mrr, recall_cap, top_k_accuracy


@pytest.mark.parametrize("fn", [mrr, recall_cap, hole, top_k_accuracy])
def test_retrieval_metrics_reject_empty_or_non_positive_k_values(fn):
    qrels = {"q1": {"d1": 1}}
    results = {"q1": {"d1": 1.0}}

    with pytest.raises(ValueError, match="k_values must not be empty"):
        fn(qrels, results, [])

    with pytest.raises(ValueError, match="positive"):
        fn(qrels, results, [0])

    with pytest.raises(ValueError, match="positive"):
        fn(qrels, results, [-1])
