import numpy as np
import pytest

import mteb
from mteb._evaluators import SummarizationEvaluator
from mteb.mocks.mock_tasks import MockSummarizationTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.timing import TimingStack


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


@pytest.mark.parametrize("nan_score", [False, True])
def test_numpy_similarity_matrix(mock_task, nan_score):
    vectors = {
        "a": [1.0, 0.0],
        "b": [0.0, 1.0],
        "c": [2.0, 1.0],
        "d": [0.5, 0.0],
        "e": [1.0, 0.5],
    }

    class NumpyEncoder(AbsEncoder):
        def encode(self, inputs, **kwargs: object):
            return np.array(
                [vectors[text] for batch in inputs for text in batch["text"]]
            )

        def similarity(self, embeddings1, embeddings2):
            if nan_score:
                return np.array([[np.nan]])
            return np.array([[-np.sum((embeddings1 - embeddings2) ** 2)]])

    evaluator = SummarizationEvaluator(
        human_summaries=[["a", "b"], ["a"]],
        machine_summaries=[["b", "c"], ["d", "e"]],
        texts=["first", "second"],
        gold_scores=[[1.0, 0.0], [0.0, 1.0]],
        task_metadata=mock_task.metadata,
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )

    if nan_score:
        with pytest.raises(ValueError, match="NaN"):
            evaluator(NumpyEncoder(), encode_kwargs={})
        return

    scores = evaluator(NumpyEncoder(), encode_kwargs={})
    assert scores["similarity_scores"] == [[0.0, -2.0], [-0.25, -0.25]]

    # d and e are equidistant from a. Only the model similarity must skip
    # this article. Both cosine and dot have opposite correlations on the two articles.
    metrics = evaluator._calculate_metrics(scores)
    assert metrics == pytest.approx(
        dict(
            spearman=1.0,
            pearson=1.0,
            cosine_spearman=0.0,
            cosine_pearson=0.0,
            dot_spearman=0.0,
            dot_pearson=0.0,
        )
    )
