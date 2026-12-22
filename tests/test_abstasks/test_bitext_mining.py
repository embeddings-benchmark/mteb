from __future__ import annotations

import pytest
from datasets import Dataset, DatasetDict

import mteb
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.text.bitext_mining import AbsTaskBitextMining
from mteb.mocks.mock_tasks import (
    MockMultilingualBitextMiningTask,
    MockMultilingualParallelBitextMiningTask,
)


@pytest.mark.parametrize(
    "task",
    [MockMultilingualBitextMiningTask(), MockMultilingualParallelBitextMiningTask()],
    ids=["subsets", "parallel_subsets"],
)
def test_evaluate_only_runs_subsets_to_run(task: AbsTaskBitextMining):
    """`mteb.evaluate` passes the missing subsets as `subsets_to_run` when it resumes from the cache."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    subsets_to_run = task.hf_subsets[-1:]

    scores = task.evaluate(
        model, "test", subsets_to_run=subsets_to_run, encode_kwargs={}
    )

    assert list(scores) == subsets_to_run


def test_push_dataset_to_hub_keeps_pairs_of_each_subset(
    monkeypatch: pytest.MonkeyPatch,
):
    """Subsets sharing a language can have different sentences in that language."""
    pushed = {}
    monkeypatch.setattr(
        DatasetDict,
        "push_to_hub",
        lambda self, repo_id, config_name="default", **kwargs: pushed.update(
            {config_name: self}
        ),
    )
    monkeypatch.setattr(
        TaskMetadata, "push_dataset_card_to_hub", lambda self, repo_name: None
    )
    pairs = {
        "eng-fra": {"sentence1": ["cat", "dog"], "sentence2": ["chat", "chien"]},
        "eng-deu": {"sentence1": ["dog", "cat"], "sentence2": ["Hund", "Katze"]},
    }
    task = MockMultilingualBitextMiningTask()
    task.metadata = task.metadata.model_copy(
        update={
            "eval_langs": {
                "eng-fra": ["eng-Latn", "fra-Latn"],
                "eng-deu": ["eng-Latn", "deu-Latn"],
            }
        }
    )
    task.dataset = {
        subset: DatasetDict({"test": Dataset.from_dict(columns)})
        for subset, columns in pairs.items()
    }
    task.data_loaded = True

    task.push_dataset_to_hub("org/dataset")

    assert {
        subset: splits["test"].to_dict() for subset, splits in pushed.items()
    } == pairs
