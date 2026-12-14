from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import mteb
from mteb.mocks.mock_tasks import (
    MockLargeClassificationTask,
    MockLargeContinuousRegressionTask,
    MockLargeRegressionTask,
)

if TYPE_CHECKING:
    from datasets import Dataset

    from mteb.abstasks import AbsTask
    from mteb.timing import TimingStack
    from mteb.types import Array


class _TrainSplitRecorder:
    """Patches `task._run_experiment` to record the train row indices used by every experiment.

    Relies on the mock tasks' `text` column being `"train {i}"`, to recover which original
    row each experiment picked. Attach it before running `task`, then read `.indices` after.
    """

    def __init__(self, task: AbsTask) -> None:
        self.indices: list[tuple[int, ...]] = []
        self._original = task._run_experiment
        task._run_experiment = self._run_experiment

    def _run_experiment(
        self,
        train_split: Dataset,
        eval_split: Dataset,
        train_embeddings: Array,
        test_embeddings: Array,
        timer: TimingStack,
        y_test: list[Any] | None = None,
    ) -> tuple[Any, list[float]]:
        self.indices.append(
            tuple(int(text.rsplit(" ", 1)[-1]) for text in train_split["text"])
        )
        return self._original(
            train_split,
            eval_split,
            train_embeddings,
            test_embeddings,
            timer=timer,
            y_test=y_test,
        )


def _train_rows_per_experiment(task: AbsTask) -> list[tuple[int, ...]]:
    """Runs `task` and returns the train rows each of its experiments was given."""
    recorder = _TrainSplitRecorder(task)
    mteb.evaluate(mteb.get_model_meta("mteb/baseline-random-encoder"), task, cache=None)
    return recorder.indices


@pytest.mark.parametrize(
    ("task_cls", "expected_indices"),
    [
        pytest.param(
            MockLargeRegressionTask,
            [
                (65, 139, 143, 40, 177, 181, 37, 178, 81, 29),
                (15, 49, 133, 82, 62, 160, 141, 101, 123, 99),
            ],
            # 200 rows over 5 distinct values: a cap per distinct value gives 5 * 8 = 40 rows
            id="regression-repeated-values",
        ),
        pytest.param(
            MockLargeContinuousRegressionTask,
            [
                (8, 172, 133, 37, 87, 56, 107, 150, 72, 190),
                (113, 157, 77, 160, 199, 30, 3, 80, 122, 58),
            ],
            # 200 rows, every value distinct: a cap per distinct value keeps all 200 of them,
            # identically in every experiment
            id="regression-distinct-values",
        ),
        pytest.param(
            MockLargeClassificationTask,
            [
                (95, 15, 30, 158, 128, 115),
                (194, 177, 9, 17, 136, 48),
            ],
            # classification keeps its cap: samples_per_label of each of the 2 labels
            id="classification-samples-per-label",
        ),
    ],
)
def test_evaluate_subset_undersamples_to_the_pinned_rows(
    task_cls: type[AbsTask], expected_indices: list[tuple[int, ...]]
):
    """Regression subsamples to n_samples, classification caps per label, both per experiment.

    The expected rows are pinned, not recomputed from the implementation, so that a change in the
    seeding, the shuffling or the quantile binning fails here instead of silently shifting scores.
    """
    assert _train_rows_per_experiment(task_cls()) == expected_indices


def test_classification_undersamples_every_label_equally():
    """Each label must contribute samples_per_label rows, whichever rows those are."""
    task = MockLargeClassificationTask()

    for idxs in _train_rows_per_experiment(task):
        # the mock's label is its row index % 2
        labels = [i % 2 for i in idxs]
        assert labels.count(0) == task.samples_per_label
        assert labels.count(1) == task.samples_per_label


def test_classification_cross_validation_keeps_all_rows_in_uneven_folds():
    """With no label reaching the cap, each row trains in two of the three folds."""
    task = MockLargeClassificationTask()
    task.is_cross_validation = True
    task.train_split = "test"
    task.n_splits = 3
    task.samples_per_label = 10

    folds = _train_rows_per_experiment(task)

    assert [len(fold) for fold in folds] == [6, 7, 7]
    for row in range(10):
        assert sum(row in fold for fold in folds) == 2


@pytest.mark.parametrize(
    "task_cls", [MockLargeRegressionTask, MockLargeContinuousRegressionTask]
)
def test_regression_keeps_small_train_split_whole(
    task_cls: type[MockLargeRegressionTask],
):
    """A train split already smaller than n_samples must be used as-is, every experiment."""
    task = task_cls()
    all_idxs = set(range(len(task.train_values)))
    task.n_samples = len(all_idxs) + 1

    indices = _train_rows_per_experiment(task)

    assert len(indices) == task.n_experiments
    assert all(set(idxs) == all_idxs for idxs in indices)
