from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from datasets import Dataset, DatasetDict
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier

import mteb
from mteb.mocks.mock_tasks import MockMultilabelClassification

if TYPE_CHECKING:
    from pathlib import Path


class _RenamedLabelMultilabelClassification(MockMultilabelClassification):
    label_column_name = "labels"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        super().load_data(num_proc=num_proc, **kwargs)
        self.dataset = self.dataset.rename_column("label", "labels")


@pytest.mark.parametrize(
    ("task_cls", "max_eval_samples", "expected_rows"),
    [
        (MockMultilabelClassification, 4, 4),
        (MockMultilabelClassification, 6, 6),
        (MockMultilabelClassification, None, 6),
        (_RenamedLabelMultilabelClassification, 4, 4),
    ],
)
def test_max_eval_samples_caps_the_scored_rows(
    tmp_path: Path,
    task_cls: type[MockMultilabelClassification],
    max_eval_samples: int | None,
    expected_rows: int,
):
    task = task_cls()
    task.max_eval_samples = max_eval_samples
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, prediction_folder=tmp_path, cache=None)

    with task._predictions_path(tmp_path).open() as f:
        predictions = json.load(f)["default"]["test"]

    assert len(predictions) == task.n_experiments
    assert all(len(experiment) == expected_rows for experiment in predictions)


class _SampledTrainMultilabelClassification(MockMultilabelClassification):
    # one neighbor and two rows per label out of a larger train split, so the score
    # depends on which training rows are drawn
    samples_per_label = 2
    evaluator_model = KNeighborsClassifier(n_neighbors=1)

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        split = Dataset.from_dict(
            {
                "text": [f"This is sentence number {i}" for i in range(12)],
                "label": [[i % 3] for i in range(12)],
            }
        )
        self.dataset = DatasetDict({"train": split, "test": split})
        self.data_loaded = True


def test_evaluating_twice_gives_the_same_scores():
    # the training rows are drawn per subset, so nothing carries over from one
    # evaluation of the same task object to the next
    task = _SampledTrainMultilabelClassification()
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    first, second = (mteb.evaluate(model, task, cache=None)[0] for _ in range(2))
    assert first.scores == second.scores


class _ConstantOutputs(MockMultilabelClassification):
    n_experiments = 1
    samples_per_label = 3
    evaluator_model = MultiOutputClassifier(KNeighborsClassifier(n_neighbors=3))

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = DatasetDict(
            {
                "train": Dataset.from_dict(
                    {"text": ["a", "b", "c"], "label": [[1], [1, 2], [1, 2]]}
                ),
                "test": Dataset.from_dict(
                    {
                        "text": ["a1", "b1", "b2", "b3", "c1", "c2"],
                        "label": [[0], [1], [1], [1], [2], [2]],
                    }
                ),
            }
        )
        self.data_loaded = True


def test_lrap_with_single_class_outputs() -> None:
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    result = mteb.evaluate(model, _ConstantOutputs(), cache=None)[0]

    # All three neighbors vote, giving positive probabilities [0, 1, 2/3].
    assert result.scores["test"][0]["lrap"] == pytest.approx((1 / 3 + 3 + 2 / 2) / 6)
