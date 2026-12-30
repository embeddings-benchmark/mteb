from __future__ import annotations

from types import SimpleNamespace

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


def test_bitext_close_scores_can_change_the_reverse_nearest_neighbor():
    import torch

    from mteb._evaluators.text.bitext_mining_evaluator import (
        BitextMiningEvaluator,
        _ReciprocalPairScorer,
    )
    from mteb.similarity_functions import max_sim

    # In one direction MaxSim takes the better of two token scores. In the
    # other it sums them, reversing the winner by less than the tolerance.
    embeddings = {
        "a": torch.eye(2).unsqueeze(1),
        "b": torch.tensor(
            [
                [[0.5, 0.50001], [0.0, -0.00002]],
                [[0.50001, 0.5], [-0.00002, 0.0]],
            ]
        ),
    }
    model = SimpleNamespace(similarity=max_sim)
    scorer = _ReciprocalPairScorer(model)
    scorer.score("a", "b", embeddings)

    direct = BitextMiningEvaluator._similarity_search(
        embeddings["b"], embeddings["a"], model
    )
    assert scorer.score("b", "a", embeddings) == direct
