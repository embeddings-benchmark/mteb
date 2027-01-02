import numpy as np
import pytest
import torch

from mteb.mocks.mock_tasks import (
    MockImageTextPairClassificationTask,
    MockPairClassificationTask,
)


@pytest.mark.parametrize(("strict", "expected"), [(False, 1.0), (True, 0.0)])
def test_image_text_pair_classification_tie(strict: bool, expected: float) -> None:
    task = MockImageTextPairClassificationTask()
    task._require_unique_winner = strict
    tied = [torch.tensor([[1.0, 1.0]])]

    assert task._compute_metrics(tied, 1, 2)["text_acc"] == expected


@pytest.mark.parametrize("high_score_more_similar", [True, False])
def test_constant_scores_do_not_depend_on_row_order(high_score_more_similar: bool):
    # a threshold can't separate pairs with the same score, so with a constant scorer
    # the metrics must not depend on whether positives are listed first or last
    task = MockPairClassificationTask()
    scores = [0.5, 0.5, 0.5, 0.5]

    positives_first = task._compute_metrics_values(
        scores, np.array([1, 1, 0, 0]), high_score_more_similar
    )
    positives_last = task._compute_metrics_values(
        scores, np.array([0, 0, 1, 1]), high_score_more_similar
    )

    assert positives_first == positives_last
    assert positives_first["accuracy"] < 1.0
    assert positives_first["f1"] < 1.0


@pytest.mark.parametrize("high_score_more_similar", [True, False])
def test_partial_ties_are_not_split(high_score_more_similar: bool):
    scores = [0.9, 0.5, 0.5, 0.1]
    if not high_score_more_similar:
        scores = [-s for s in scores]
    task = MockPairClassificationTask()

    # the positive and the negative with score 0.5 can't be told apart by any threshold
    tied_positive_first = task._compute_metrics_values(
        scores, np.array([1, 1, 0, 0]), high_score_more_similar
    )
    tied_negative_first = task._compute_metrics_values(
        scores, np.array([1, 0, 1, 0]), high_score_more_similar
    )

    assert tied_positive_first == tied_negative_first
    assert tied_positive_first["accuracy"] == pytest.approx(0.75)
    assert tied_positive_first["f1"] == pytest.approx(0.8)


def test_scores_without_ties_are_unchanged():
    task = MockPairClassificationTask()
    metrics = task._compute_metrics_values(
        [0.9, 0.8, 0.3, 0.1], np.array([1, 1, 0, 0]), True
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0


@pytest.mark.parametrize("high_score_more_similar", [True, False])
def test_all_positive_threshold_is_considered(high_score_more_similar: bool):
    # every pair is positive, so predicting all of them as positive is the best threshold
    scores = [0.9, 0.5, 0.1]
    if not high_score_more_similar:
        scores = [-s for s in scores]
    task = MockPairClassificationTask()
    metrics = task._compute_metrics_values(
        scores, np.array([1, 1, 1]), high_score_more_similar
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["recall"] == 1.0


def test_all_negative_threshold_is_considered():
    # the lowest scored pair is the only positive, so predicting every pair as negative
    # gives the best accuracy, and predicting every pair as positive gives the best f1
    task = MockPairClassificationTask()
    metrics = task._compute_metrics_values(
        [0.9, 0.8, 0.7, 0.1], np.array([0, 0, 0, 1]), True
    )
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx(0.4)


def test_constant_scores_use_the_all_positive_threshold():
    task = MockPairClassificationTask()
    metrics = task._compute_metrics_values(
        [0.5, 0.5, 0.5, 0.5], np.array([1, 1, 1, 0]), True
    )
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx(6 / 7)


def test_image_text_pair_classification_rejects_nan_winner():
    task = MockImageTextPairClassificationTask()
    with pytest.raises(ValueError, match="NaN"):
        task._compute_metrics([torch.tensor([[torch.nan, 0.2], [0.1, 0.8]])], 2, 2)


def test_single_row_v2_dataset_evaluate_and_statistics():
    from datasets import Dataset, DatasetDict

    import mteb

    task = MockPairClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["hello world"],
                    "sentence2": ["hello there"],
                    "labels": [1],
                }
            )
        }
    )
    task.data_loaded = True

    model = mteb.get_model("mteb/baseline-random-encoder")
    scores = task.evaluate(model, split="test", encode_kwargs={"batch_size": 2})
    assert scores["default"]["similarity_accuracy"] == 1.0

    stats = task._calculate_descriptive_statistics_from_split("test")
    assert stats["num_samples"] == 1


def test_single_row_v1_nested_dataset_still_unpacks():
    from datasets import Dataset, DatasetDict

    import mteb

    task = MockPairClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": [["hello world", "foo bar"]],
                    "sentence2": [["hello world", "unrelated text"]],
                    "labels": [[1, 0]],
                }
            )
        }
    )
    task.data_loaded = True

    model = mteb.get_model("mteb/baseline-random-encoder")
    scores = task.evaluate(model, split="test", encode_kwargs={"batch_size": 2})
    assert "max_accuracy" in scores["default"]

    stats = task._calculate_descriptive_statistics_from_split("test")
    assert stats["num_samples"] == 2
