import numpy as np
import pytest
import torch
from datasets import Dataset

import mteb
from mteb._evaluators import PairClassificationEvaluator
from mteb.mocks.mock_tasks import MockPairClassificationTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.timing import TimingStack
from mteb.types import PromptType

TOL = 0.0001


class TestPairClassificationEvaluator:
    def test_accuracy(self):
        task = MockPairClassificationTask()
        task.load_data()

        evaluator = PairClassificationEvaluator(
            task.dataset["test"],
            input1_column_name="sentence1",
            input2_column_name="sentence2",
            task_metadata=task.metadata,
            hf_split="test",
            hf_subset="test",
            input1_prompt_type=None,
            input2_prompt_type=None,
            timer=TimingStack(),
        )
        distances = evaluator(
            mteb.get_model("mteb/baseline-random-encoder"),
            encode_kwargs={"batch_size": 32},
        )
        assert distances["cosine_scores"] == pytest.approx(
            [0.7375020980834961, 0.7731508016586304], TOL
        )
        assert distances["euclidean_distances"] == pytest.approx(
            [2.4108424186706543, 2.1905980110168457], TOL
        )
        assert distances["manhattan_distances"] == pytest.approx(
            [11.177837371826172, 10.721406936645508], TOL
        )
        assert distances["similarity_scores"] == pytest.approx(
            [0.7375020384788513, 0.7731509208679199], TOL
        )
        assert distances["dot_scores"] == pytest.approx(
            [7.974165916442871, 8.176445960998535], TOL
        )

    @pytest.mark.parametrize(
        ("make_array", "dtype"),
        [
            pytest.param(np.asarray, np.int8, id="numpy-int8"),
            pytest.param(np.asarray, np.uint8, id="numpy-uint8"),
            pytest.param(torch.tensor, torch.int8, id="torch-int8"),
            pytest.param(np.asarray, np.float16, id="numpy-float16"),
            pytest.param(torch.tensor, torch.float16, id="torch-float16"),
            pytest.param(torch.tensor, torch.bfloat16, id="torch-bfloat16"),
        ],
    )
    def test_low_precision_dot_scores(self, make_array, dtype):
        task = MockPairClassificationTask()
        task.load_data()
        dataset = task.dataset["test"]

        # The positive pair's dot product wraps below the negative pair's in
        # int8/uint8 and exceeds the finite range of float16.
        left = [[102] * 8, [10] * 8]
        right = [[102] * 8, [11] + [0] * 7]
        expected = (
            (np.asarray(left, dtype=np.float32) * np.asarray(right, dtype=np.float32))
            .sum(axis=1)
            .tolist()
        )
        embeddings = iter(
            (make_array(left, dtype=dtype), make_array(right, dtype=dtype))
        )

        class FixedPairEncoder(AbsEncoder):
            mteb_model_meta = ModelMeta.create_empty(
                overwrites={"similarity_fn_name": ScoringFunction.DOT_PRODUCT}
            )

            def encode(self, inputs, **kwargs: object):
                return next(embeddings)

        evaluator = PairClassificationEvaluator(
            dataset,
            input1_column_name=task.input1_column_name,
            input2_column_name=task.input2_column_name,
            task_metadata=task.metadata,
            hf_split="test",
            hf_subset="test",
            input1_prompt_type=task.input1_prompt_type,
            input2_prompt_type=task.input2_prompt_type,
            timer=TimingStack(),
        )
        distances = evaluator(FixedPairEncoder(), encode_kwargs={"batch_size": 2})
        assert distances["dot_scores"] == expected
        assert distances["similarity_scores"] == expected

        scores = task._compute_metrics(distances, dataset[task.label_column_name])
        assert scores["dot_ap"] == 1.0
        assert scores["similarity_ap"] == 1.0

    @pytest.mark.parametrize(
        "make_array",
        [pytest.param(np.asarray, id="numpy"), pytest.param(torch.tensor, id="torch")],
    )
    def test_repeated_texts_encoded_once_per_column(self, make_array):
        task = MockPairClassificationTask()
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

        def evaluate(input1_column_name, input2_column_name, dataset=dataset):
            evaluator = PairClassificationEvaluator(
                dataset,
                input1_column_name=input1_column_name,
                input2_column_name=input2_column_name,
                task_metadata=task.metadata,
                hf_split="test",
                hf_subset="test",
                input1_prompt_type=PromptType.query,
                input2_prompt_type=PromptType.document,
                timer=TimingStack(),
            )
            return evaluator(CountingEncoder(), encode_kwargs={"batch_size": 2})

        distances = evaluate("sentence1", "sentence2")
        assert calls == [
            (PromptType.query, ["a", "b", "c"]),
            (PromptType.document, ["b", "a", "d"]),
        ]

        expected_calls = calls.copy()
        calls.clear()
        assert evaluate({"sentence1": "text"}, {"sentence2": "text"}) == distances
        assert calls == expected_calls

        # One pair at a time, so that no text repeats
        for row in range(len(dataset)):
            expected = evaluate("sentence1", "sentence2", dataset.select([row]))
            assert expected == {name: [v[row]] for name, v in distances.items()}
