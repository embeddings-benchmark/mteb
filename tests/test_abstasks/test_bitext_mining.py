from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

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


@pytest.mark.parametrize("ragged", [False, True])
def test_bitext_max_sim_can_be_asymmetric_after_a_symmetric_pair(ragged: bool):
    import torch

    from mteb._evaluators.text.bitext_mining_evaluator import _ReciprocalPairScorer
    from mteb.models.model_meta import ModelMeta, ScoringFunction
    from mteb.similarity_functions import max_sim

    one = torch.eye(2).unsqueeze(1)
    two = torch.tensor([[[0.3, 0.6], [0.3, -0.5]], [[0.6, 0.3], [-0.5, 0.3]]])
    embeddings = {"a": one, "b": one, "c": two}
    if ragged:
        embeddings = {
            "a": list(one),
            "b": list(one),
            "c": [two[0], torch.cat((two[1], torch.tensor([[-0.1, -0.1]])))],
        }
    meta = ModelMeta.create_empty(
        overwrites={"similarity_fn_name": ScoringFunction.MAX_SIM}
    )
    scorer = _ReciprocalPairScorer(
        SimpleNamespace(similarity=max_sim, mteb_model_meta=meta)
    )

    for source, target in [("a", "b"), ("b", "a"), ("a", "c"), ("c", "a")]:
        direct = max_sim(embeddings[source], embeddings[target]).argmax(dim=1)
        hits = scorer.score(source, target, embeddings)
        assert [hit["corpus_id"] for hit in hits] == direct.tolist()


def test_bitext_reuses_symmetric_scores_after_one_probe():
    import torch

    from mteb._evaluators.text.bitext_mining_evaluator import _ReciprocalPairScorer
    from mteb.models.model_meta import ModelMeta, ScoringFunction
    from mteb.similarity_functions import dot_score

    meta = ModelMeta.create_empty(
        overwrites={"similarity_fn_name": ScoringFunction.DOT_PRODUCT}
    )
    similarity = Mock(wraps=dot_score)
    scorer = _ReciprocalPairScorer(
        SimpleNamespace(similarity=similarity, mteb_model_meta=meta)
    )
    embeddings = {"a": torch.eye(2), "b": torch.eye(2), "c": torch.eye(2).flip(0)}
    for source, target in [("a", "b"), ("b", "a"), ("a", "c"), ("c", "a")]:
        scorer.score(source, target, embeddings)

    assert similarity.call_count == 3
