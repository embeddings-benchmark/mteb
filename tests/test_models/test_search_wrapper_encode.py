import pytest
import torch
from datasets import Dataset

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks.mock_tasks import (
    MockBitextMiningTask,
    MockPairClassificationTask,
    MockRetrievalTask,
)
from mteb.models import SearchEncoderWrapper
from mteb.models.models_protocols import EncoderProtocol
from mteb.models.search_wrappers import rerank_top_ranked_documents


@pytest.mark.parametrize(
    "task",
    [
        MockRetrievalTask(),
        MockPairClassificationTask(),  # uses model.similarity_pairwise
        MockBitextMiningTask(),  # uses model.similarity
    ],
)
@pytest.mark.parametrize("model", [mteb.get_model("mteb/baseline-random-encoder")])
def test_benchmark_datasets(task: AbsTask, model: mteb.EncoderProtocol):
    """Test that a task can be fetched and run"""
    model = SearchEncoderWrapper(model)
    assert isinstance(model, EncoderProtocol)
    mteb.evaluate(model, task, cache=None)


@pytest.mark.parametrize("layout", ["coo", "uncoalesced_coo", "csr"])
def test_rerank_top_ranked_documents_sparse_tensors(layout: str):
    """rerank_top_ranked_documents handles sparse COO/CSR query and corpus tensors."""
    # Uncoalesced COO has duplicate entries at (0, 1) summing to 2.0 + 1.0 = 3.0.
    q_coo = torch.sparse_coo_tensor(
        torch.tensor([[0, 0, 1], [1, 1, 2]]),
        torch.tensor([2.0, 1.0, 4.0]),
        size=(2, 4),
    )
    d_coo = torch.sparse_coo_tensor(
        torch.tensor([[0, 1, 1, 2], [1, 1, 2, 2]]),
        torch.tensor([1.0, 2.0, 0.5, 3.0]),
        size=(3, 4),
    )
    if layout == "coo":
        q_emb = q_coo.coalesce()
        d_emb = d_coo.coalesce()
        expected_layout = torch.sparse_coo
    elif layout == "uncoalesced_coo":
        q_emb = q_coo
        d_emb = d_coo
        expected_layout = torch.sparse_coo
    else:
        q_emb = q_coo.coalesce().to_sparse_csr()
        d_emb = d_coo.coalesce().to_sparse_csr()
        expected_layout = torch.sparse_csr

    seen_layouts: list[tuple[torch.layout, torch.layout]] = []

    def sparse_similarity(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        seen_layouts.append((q.layout, d.layout))
        q_dense = q.to_dense() if q.layout != torch.strided else q
        d_dense = d.to_dense() if d.layout != torch.strided else d
        return q_dense @ d_dense.T

    corpus = Dataset.from_dict({"id": ["d0", "d1", "d2"], "text": ["a", "b", "c"]})
    top_ranked = {"q0": ["d2", "d1", "d0"], "q1": ["d0", "d2"]}
    metadata = MockRetrievalTask().metadata

    sparse_heaps = rerank_top_ranked_documents(
        query_embeddings=q_emb,
        query_idx_to_id={0: "q0", 1: "q1"},
        task_corpus=corpus,
        top_ranked=top_ranked,
        top_k=2,
        task_metadata=metadata,
        hf_split="test",
        hf_subset="default",
        encode_kwargs={"show_progress_bar": False},
        encode_fn=lambda *args, **kwargs: d_emb,
        similarity_fn=sparse_similarity,
    )
    dense_heaps = rerank_top_ranked_documents(
        query_embeddings=q_coo.to_dense(),
        query_idx_to_id={0: "q0", 1: "q1"},
        task_corpus=corpus,
        top_ranked=top_ranked,
        top_k=2,
        task_metadata=metadata,
        hf_split="test",
        hf_subset="default",
        encode_kwargs={"show_progress_bar": False},
        encode_fn=lambda *args, **kwargs: d_coo.to_dense(),
        similarity_fn=lambda q, d: q @ d.T,
    )

    assert seen_layouts == [(expected_layout, expected_layout)] * 2
    for qid in ("q0", "q1"):
        sparse_ranked = sorted(sparse_heaps[qid], reverse=True)
        dense_ranked = sorted(dense_heaps[qid], reverse=True)
        assert [doc_id for _, doc_id in sparse_ranked] == [
            doc_id for _, doc_id in dense_ranked
        ]
        assert [score for score, _ in sparse_ranked] == pytest.approx(
            [score for score, _ in dense_ranked]
        )
