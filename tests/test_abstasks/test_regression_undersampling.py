from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from datasets import Dataset, DatasetDict

from mteb.mocks.mock_tasks import MockClassificationTask, MockRegressionTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.timing import TimingStack

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.types import Array, BatchedInput


class _DeterministicEncoder(AbsEncoder):
    mteb_model_meta = ModelMeta.create_empty()

    def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> np.ndarray:
        n = sum(len(batch["text"]) for batch in inputs)
        rng = np.random.default_rng(0)
        return rng.standard_normal((n, 4)).astype(np.float32)


class _LargeRegressionTask(MockRegressionTask):
    n_experiments: int = 3
    n_samples: int = 60

    def __init__(self, train_values: list[float | int]) -> None:
        super().__init__()
        self._train_values = train_values
        self.observed_train_sizes: list[int] = []
        self.observed_train_texts: list[tuple[str, ...]] = []

    def load_data(self, **kwargs: Any) -> None:
        self.dataset = DatasetDict(
            {
                "train": Dataset.from_dict(
                    {
                        "text": [f"train {i}" for i in range(len(self._train_values))],
                        "value": self._train_values,
                    }
                ),
                "test": Dataset.from_dict(
                    {
                        "text": [f"test {i}" for i in range(10)],
                        "value": [float(i) for i in range(10)],
                    }
                ),
            }
        )

    def _run_experiment(
        self,
        train_split: Dataset,
        eval_split: Dataset,
        train_embeddings: Array,
        test_embeddings: Array,
        timer: TimingStack,
        y_test: list[Any] | None = None,
    ) -> tuple[Any, list[float]]:
        self.observed_train_sizes.append(len(train_split))
        self.observed_train_texts.append(tuple(train_split["text"]))
        return super()._run_experiment(
            train_split,
            eval_split,
            train_embeddings,
            test_embeddings,
            timer=timer,
            y_test=y_test,
        )


def test_regression_evaluate_subset_uses_n_samples_for_discrete_targets():
    """Discrete regression targets (e.g. years) must use n_samples, not samples_per_label=8."""
    # 5 distinct years across 200 rows: classification undersampling would cap at 5*8=40 rows.
    train_values = [2010 + (i % 5) for i in range(200)]
    task = _LargeRegressionTask(train_values)
    task.load_data()
    model = _DeterministicEncoder()

    task._evaluate_subset(
        model,
        task.dataset,
        encode_kwargs={},
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )

    assert task.observed_train_sizes == [60, 60, 60]
    assert len(set(task.observed_train_texts)) == 3


def test_regression_evaluate_subset_uses_n_samples_for_continuous_targets():
    """Continuous unique regression targets must subsample to n_samples with distinct seeds."""
    train_values = [float(i) / 200.0 for i in range(200)]
    task = _LargeRegressionTask(train_values)
    task.load_data()
    model = _DeterministicEncoder()

    task._evaluate_subset(
        model,
        task.dataset,
        encode_kwargs={},
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )

    assert task.observed_train_sizes == [60, 60, 60]
    assert len(set(task.observed_train_texts)) == 3


@pytest.mark.parametrize(
    "train_values",
    [
        [2010 + (i % 5) for i in range(200)],
        [float(i) / 200.0 for i in range(200)],
    ],
)
def test_regression_undersample_indices_matches_stratified_subsampling_bit_exact(
    train_values: list[float | int],
):
    """_undersample_indices must select the exact same row indices as _undersample_data."""
    task = _LargeRegressionTask(train_values)
    task.load_data()
    train_ds = task.dataset["train"]

    for exp_num in range(task.n_experiments):
        indexed = train_ds.add_column("__idx__", list(range(len(train_ds))))
        expected_idxs = task.stratified_subsampling(
            DatasetDict({"train": indexed}),
            seed=task.seed + exp_num,
            splits=["train"],
            label=task.label_column_name,
            n_samples=task.n_samples,
        )["train"]["__idx__"]

        _, actual_idxs = task._undersample_indices(
            train_values, None, experiment_num=exp_num
        )
        subsampled_ds, _, data_idxs = task._undersample_data(train_ds, exp_num, None)

        assert actual_idxs == expected_idxs
        assert data_idxs == expected_idxs
        assert subsampled_ds["text"] == train_ds.select(expected_idxs)["text"]


def test_regression_undersample_indices_keeps_all_rows_when_smaller_than_n_samples():
    train_values = [float(i) for i in range(20)]
    task = _LargeRegressionTask(train_values)
    task.n_samples = 60

    idxs, selected = task._undersample_indices(train_values, None, experiment_num=0)

    assert idxs == []
    assert selected == list(range(20))


def test_classification_undersample_indices_still_uses_samples_per_label():
    task = MockClassificationTask()
    labels = [0] * 30 + [1] * 30
    _, selected = task._undersample_indices(labels, None, experiment_num=0)

    assert len(selected) == 2 * task.samples_per_label
    counts = np.bincount([labels[i] for i in selected])
    assert counts.tolist() == [task.samples_per_label, task.samples_per_label]
