import numpy as np
import pytest
import torch
from datasets import Dataset

import mteb
from mteb._evaluators import AnySTSEvaluator
from mteb.mocks.mock_tasks import MockSTSTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.timing import TimingStack
from mteb.types import PromptType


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
    "make_array",
    [pytest.param(np.asarray, id="numpy"), pytest.param(torch.tensor, id="torch")],
)
def test_repeated_texts_encoded_once_per_column(make_array, mock_task):
    dataset = Dataset.from_dict(
        {
            "sentence1": ["a", "b", "a", "c", "b"],
            "sentence2": ["b", "a", "a", "d", "d"],
        }
    )
    vectors = {"a": [1.0, 0.0], "b": [0.6, 0.8], "c": [0.0, 1.0], "d": [-1.0, 0.5]}
    calls = []

    class CountingEncoder(AbsEncoder):
        def encode(self, inputs, **kwargs: object):
            texts = [text for batch in inputs for text in batch["text"]]
            calls.append((kwargs["prompt_type"], texts))
            return make_array([vectors[text] for text in texts])

    def evaluate(column_names):
        evaluator = AnySTSEvaluator(
            dataset,
            column_names,
            task_metadata=mock_task.metadata,
            hf_split="test",
            hf_subset="default",
            input1_prompt_type=PromptType.query,
            input2_prompt_type=PromptType.document,
            timer=TimingStack(),
        )
        return evaluator(CountingEncoder(), encode_kwargs={"batch_size": 2})

    scores = evaluate(("sentence1", "sentence2"))
    assert calls == [
        (PromptType.query, ["a", "b", "c"]),
        (PromptType.document, ["b", "a", "d"]),
    ]

    # Column mappings are encoded row by row.
    calls.clear()
    expected = evaluate(({"sentence1": "text"}, {"sentence2": "text"}))
    assert [len(texts) for _, texts in calls] == [5, 5]
    assert scores == expected
