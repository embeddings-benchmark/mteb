from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from datasets import Dataset, DatasetDict
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier

import mteb
from mteb.mocks.mock_tasks import MockMultilabelClassification
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from pathlib import Path

    from torch.utils.data import DataLoader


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


class _CoordinateEncoder(AbsEncoder):
    mteb_model_meta = ModelMeta.create_empty()

    def encode(self, inputs: DataLoader, **kwargs: Any) -> np.ndarray:
        return np.array([[float(text)] for batch in inputs for text in batch["text"]])


def _label_task(
    train_labels: list[list[str]], test_labels: list[list[str]]
) -> MockMultilabelClassification:
    task = MockMultilabelClassification(seed=42)
    task.n_experiments = 2
    # Five copies of each point give unanimous votes with the default five neighbors.
    task.samples_per_label = 5 * len(train_labels)
    task.dataset = DatasetDict(
        train=Dataset.from_dict(
            {
                "text": [str(i) for i in range(len(train_labels))] * 5,
                "label": train_labels * 5,
            }
        ),
        test=Dataset.from_dict({"text": ["0.1", "0.9"], "label": test_labels}),
    )
    task.data_loaded = True
    return task


@pytest.mark.parametrize("multioutput", [False, True], ids=["knn", "logistic"])
@pytest.mark.parametrize(
    ("train_labels", "test_labels", "expected_predictions", "lrap"),
    [
        pytest.param(
            [["a", "b"], ["c"]],
            [["a"], ["c"]],
            [[1, 1, 0], [0, 0, 1]],
            3 / 4,
            id="training-only-false-positive",
        ),
        pytest.param(
            [["a"], ["c"]],
            [["a", "b"], ["c"]],
            [[1, 0, 0], [0, 0, 1]],
            11 / 12,
            id="test-only-false-negative",
        ),
        pytest.param(
            [["a"], ["a", "c"]],
            [["a", "b"], ["a", "c"]],
            [[1, 0, 0], [1, 0, 1]],
            11 / 12,
            id="one-varying-output",
        ),
    ],
)
def test_scores_and_predictions_keep_labels_present_in_only_one_split(
    tmp_path: Path,
    train_labels: list[list[str]],
    test_labels: list[list[str]],
    expected_predictions: list[list[int]],
    lrap: float,
    multioutput: bool,
) -> None:
    task = _label_task(train_labels, test_labels)
    if multioutput:
        task.evaluator_model = MultiOutputClassifier(
            LogisticRegression(random_state=42)
        )

    scores = task.evaluate(
        _CoordinateEncoder(), encode_kwargs={}, prediction_folder=tmp_path
    )["default"]

    # Only the second row is exact. The first has one correct label out of two.
    expected = {"accuracy": 1 / 2, "hamming": 3 / 4, "f1": 2 / 3, "lrap": lrap}
    for metric, value in expected.items():
        assert scores[metric] == pytest.approx(value)
    for experiment in scores["scores_per_experiment"]:
        assert experiment == pytest.approx(expected)

    with task._predictions_path(tmp_path).open() as f:
        predictions = json.load(f)["default"]["test"]
    assert predictions == [expected_predictions] * task.n_experiments


def test_eval_cap_cannot_hide_a_training_label() -> None:
    task = _label_task([["a", "b"], ["c"]], [["a"], ["c"]])
    task.dataset["test"] = Dataset.from_dict(
        {
            "text": ["0.1", "0.9"] * 5 + ["0.25"],
            "label": [["a"], ["c"]] * 5 + [["a", "b"]],
        }
    )
    # The four sampled rows omit the only occurrence of b in the test split.
    task.max_eval_samples = 4
    result = mteb.evaluate(_CoordinateEncoder(), task, cache=None, co2_tracker=False)[0]
    assert result.scores["test"][0]["accuracy"] == 0.5
    assert result.scores["test"][0]["main_score"] == 0.75


def test_unpredicted_training_label_does_not_lower_macro_f1() -> None:
    task = _label_task([["a"], ["b"], ["c"]], [["a"], ["b"]])
    scores = task.evaluate(_CoordinateEncoder(), encode_kwargs={})["default"]
    assert scores["f1"] == 1.0


def test_constant_positive_label_keeps_its_rank_among_fitted_outputs() -> None:
    task = _label_task([["a", "z"], ["b", "z"]], [["b", "z"], ["b", "z"]])
    task.evaluator_model = MultiOutputClassifier(LogisticRegression(random_state=42))
    scores = task.evaluate(_CoordinateEncoder(), encode_kwargs={})["default"]

    # At 0.1 the ranking is z, a, b, so the two relevant labels score 1 and 2/3.
    # At 0.9 both relevant labels outrank a.
    assert scores["lrap"] == pytest.approx(11 / 12)
    assert scores["accuracy"] == 0.5


def test_all_training_columns_are_constant() -> None:
    task = _label_task([["a"]], [["a", "b"], ["b"]])
    task.evaluator_model = MultiOutputClassifier(LogisticRegression(random_state=42))
    scores = task.evaluate(_CoordinateEncoder(), encode_kwargs={})["default"]

    assert scores["accuracy"] == 0.0
    assert scores["hamming"] == 0.25
    assert scores["f1"] == pytest.approx(1 / 3)
    assert scores["lrap"] == 0.75


def test_single_label_keeps_one_prediction_column(tmp_path: Path) -> None:
    task = _label_task([["a"]], [["a"], []])
    scores = task.evaluate(
        _CoordinateEncoder(), encode_kwargs={}, prediction_folder=tmp_path
    )["default"]
    with task._predictions_path(tmp_path).open() as f:
        predictions = json.load(f)["default"]["test"]
    assert predictions == [[[1], [1]]] * task.n_experiments
    assert scores["accuracy"] == 0.5
    assert scores["f1"] == pytest.approx(2 / 3)


def test_no_observed_or_predicted_labels_has_finite_f1() -> None:
    # One vote for each label gives no majority for any of them.
    task = _label_task([["a"], ["b"], ["c"], ["d"], ["e"]], [[], []])
    task.samples_per_label = 1
    scores = task.evaluate(_CoordinateEncoder(), encode_kwargs={})["default"]
    assert scores["accuracy"] == 1.0
    assert scores["f1"] == 0.0
