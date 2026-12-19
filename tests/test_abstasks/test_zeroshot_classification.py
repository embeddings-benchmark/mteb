from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from torch.utils.data import DataLoader

import mteb
from mteb.abstasks import AbsTaskZeroShotClassification
from mteb.mocks.mock_tasks import (
    MockTextZeroShotClassificationTask,
)
from mteb.models.abs_encoder import AbsEncoder


def test_normalize_labels_keeps_integer_labels():
    assert AbsTaskZeroShotClassification._normalize_labels([1, 0], ["a", "b"]) == [
        1,
        0,
    ]


def test_normalize_labels_maps_string_labels_to_candidate_indices():
    assert AbsTaskZeroShotClassification._normalize_labels(
        ["b", "a", "b"], ["a", "b"]
    ) == [1, 0, 1]


def test_normalize_labels_raises_on_unknown_string_labels():
    with pytest.raises(ValueError, match="get_candidate_labels"):
        AbsTaskZeroShotClassification._normalize_labels(["c", "a"], ["a", "b"])


def test_zeroshot_classification_scores_with_string_labels():
    """String labels are scored correctly with scikit-learn >= 1.9.

    Regression test for https://github.com/embeddings-benchmark/mteb/issues/4784:
    predictions are integer indices into the candidate labels, and mixing them
    with string labels raises an error in scikit-learn >= 1.9 (and silently
    produced an accuracy of 0.0 before).
    """
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    results = mteb.evaluate(
        model, MockTextZeroShotClassificationTask(), cache=None, co2_tracker=False
    )

    scores = results[0].scores["test"][0]
    assert scores["accuracy"] == 1.0
    assert scores["f1"] == 1.0
    assert scores["f1_weighted"] == 1.0
    assert scores["precision"] == 1.0
    assert scores["precision_weighted"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["recall_weighted"] == 1.0
    assert scores["ap"] == 1.0
    assert scores["ap_weighted"] == 1.0


def test_zeroshot_classification_is_converted_to_retrieval_format():
    task = MockTextZeroShotClassificationTask()
    task.load_data()

    split = task.dataset["default"]["test"]
    assert list(split["corpus"]["text"]) == task.get_candidate_labels()
    assert list(split["queries"]["id"]) == ["0", "1"]
    assert split["relevant_docs"] == {"0": {"0": 1}, "1": {"1": 1}}
    assert split["top_ranked"] is None


def test_zeroshot_classification_reports_retrieval_scores():
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    results = mteb.evaluate(
        model, MockTextZeroShotClassificationTask(), cache=None, co2_tracker=False
    )

    scores = results[0].scores["test"][0]
    assert scores["accuracy"] == scores["hit_rate_at_1"] == scores["main_score"]
    assert "ndcg_at_1" in scores


def test_zeroshot_classification_encodes_without_prompt_type():
    """Inputs and labels are encoded without a prompt type, as before zero-shot classification became retrieval."""
    prompt_types = []

    class MockEncoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any) -> np.ndarray:
            prompt_types.append(kwargs.get("prompt_type"))
            return np.ones((len(inputs.dataset), 10))

    mteb.evaluate(
        MockEncoder(),
        MockTextZeroShotClassificationTask(),
        cache=None,
        co2_tracker=False,
    )

    assert prompt_types
    assert all(prompt_type is None for prompt_type in prompt_types)


def test_zeroshot_classification_with_category_labels():
    """`*2c` categories treat the candidate labels (categories) as text."""
    task = MockTextZeroShotClassificationTask()
    task.metadata = task.metadata.model_copy(update={"category": "t2c"})
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    results = mteb.evaluate(model, task, cache=None, co2_tracker=False)

    assert results[0].scores["test"][0]["accuracy"] == 1.0
