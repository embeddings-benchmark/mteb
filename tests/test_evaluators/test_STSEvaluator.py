import numpy as np
import pytest

import mteb
from mteb._evaluators import AnySTSEvaluator
from mteb.mocks.mock_tasks import MockPairClassificationTask, MockSTSTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.timing import TimingStack


# Fixtures
@pytest.fixture
def model():
    return mteb.get_model("mteb/baseline-random-encoder")


@pytest.fixture
def mock_task():
    task = MockSTSTask()
    task.load_data()
    return task


def test_output_structure(model, mock_task):
    """Test that the evaluator returns the expected output structure and scores."""
    test_data = mock_task.dataset["test"]

    evaluator = AnySTSEvaluator(
        test_data,
        mock_task.column_names,
        gold_scores=list(map(mock_task._normalize, test_data["score"])),
        task_metadata=mock_task.metadata,
        hf_subset="default",
        hf_split="test",
        input1_prompt_type=None,
        input2_prompt_type=None,
        timer=TimingStack(),
    )
    scores = evaluator(model, encode_kwargs={"batch_size": 32})

    # Check basic structure
    assert isinstance(scores, dict)

    assert "cosine_scores" in scores
    assert "manhattan_distances" in scores
    assert "euclidean_distances" in scores
    assert "similarity_scores" in scores


@pytest.mark.parametrize(
    ("task", "metric"),
    [(MockSTSTask(), "cosine_spearman"), (MockPairClassificationTask(), "cosine_ap")],
)
@pytest.mark.parametrize("negative_left", [[1, 0], [0, 0]])
def test_zero_embedding_cosine(task, metric, negative_left):
    task.load_data()
    # The positive pair has cosine 1/sqrt(10). A zero vector must not outrank it.
    embeddings = iter(([[1, 0], negative_left], [[1, 3], [0, 0]]))

    class FixedEncoder(AbsEncoder):
        def encode(self, inputs, **kwargs: object):
            return np.asarray(next(embeddings), dtype=np.float32)

    scores = task._evaluate_subset(
        FixedEncoder(),
        task.dataset["test"],
        encode_kwargs={"batch_size": 2},
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )
    assert scores[metric] == pytest.approx(1.0)
