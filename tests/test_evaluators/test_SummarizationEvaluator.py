from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import mteb
from mteb._evaluators import SummarizationEvaluator
from mteb.mocks.mock_tasks import MockSummarizationTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.timing import TimingStack

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput


# Fixtures
@pytest.fixture
def model():
    return mteb.get_model("mteb/baseline-random-encoder")


@pytest.fixture
def mock_task():
    task = MockSummarizationTask()
    task.load_data()
    return task


def test_basic_functionality(model, mock_task):
    """Test basic functionality and proper initialization."""
    test_data = mock_task.dataset["test"]

    evaluator = SummarizationEvaluator(
        human_summaries=test_data["human_summaries"],
        machine_summaries=test_data["machine_summaries"],
        texts=test_data["text"],
        gold_scores=test_data["relevance"],
        task_metadata=mock_task.metadata,
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )

    # Check that data is properly stored
    assert evaluator.human_summaries == test_data["human_summaries"]
    assert evaluator.machine_summaries == test_data["machine_summaries"]
    assert evaluator.gold_scores == test_data["relevance"]


@pytest.mark.parametrize(
    "scoring_fn",
    [ScoringFunction.EUCLIDEAN, ScoringFunction.MANHATTAN],
)
def test_summarization_evaluator_supports_distance_metrics_and_skips_constant_sim_scores(
    scoring_fn: ScoringFunction,
):
    """Distance-based encoders must work on 1D summary vectors and not poison scores with NaN."""

    # Sample 0 has human=[1, 0] and machine summaries equidistant in both L2 and L1
    # (distance 1.0: [2, 0], [0, 0], [1, 1] for L2; for L1 [2, 0] and [0, 0] have L1=1,
    # [1, 1] has L1=1 -> ALL THREE have L2=-1.0 AND L1=-1.0, while cosine & dot vary!).
    # Sample 1 has distinct distances matching the gold ranking [3.0, 2.0, 1.0].
    class _FixedDistanceEncoder(AbsEncoder):
        mteb_model_meta = ModelMeta.create_empty(
            overwrites={"similarity_fn_name": scoring_fn}
        )

        def __init__(self) -> None:
            self._call = 0

        def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> np.ndarray:
            self._call += 1
            if self._call == 1:
                return np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
            return np.array(
                [
                    [2.0, 0.0],
                    [1.0, 1.0],
                    [0.0, 0.0],
                    [1.1, 0.0],
                    [1.5, 1.0],
                    [0.5, 3.0],
                ],
                dtype=np.float32,
            )

    evaluator = SummarizationEvaluator(
        human_summaries=[["h0"], ["h1"]],
        machine_summaries=[["m0a", "m0b", "m0c"], ["m1a", "m1b", "m1c"]],
        texts=["t0", "t1"],
        gold_scores=[[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]],
        task_metadata=MockSummarizationTask().metadata,
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )

    distances = evaluator(_FixedDistanceEncoder(), encode_kwargs={})
    # Sample 0 must be skipped because its model sim_scores are constant (-1.0, -1.0, -1.0).
    assert len(distances["similarity_scores"]) == 1

    metrics = evaluator._calculate_metrics(distances)
    assert math.isfinite(metrics["pearson"])
    assert math.isfinite(metrics["spearman"])
    assert metrics["spearman"] == pytest.approx(1.0)
