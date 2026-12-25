from __future__ import annotations

import pytest

import mteb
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


@pytest.mark.parametrize("reciprocal", [False, True])
def test_bitext_rejects_nan_in_later_chunk(reciprocal: bool):
    import torch

    from mteb._evaluators.text.bitext_mining_evaluator import (
        BitextMiningEvaluator,
        _ReciprocalPairScorer,
    )

    model = mteb.get_model("mteb/baseline-random-encoder")
    queries = torch.tensor([[1.0]])
    corpus = torch.tensor([[1.0], [torch.nan]])
    if reciprocal:
        with pytest.raises(ValueError, match="NaN"):
            _ReciprocalPairScorer(model).score("a", "b", {"a": queries, "b": corpus})
    else:
        with pytest.raises(ValueError, match="NaN"):
            BitextMiningEvaluator._similarity_search(
                queries, corpus, model, corpus_chunk_size=1
            )
