from pathlib import Path

import torch

import mteb
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta


def test_two_stage_reranking(tmp_path: Path):
    de = mteb.get_model("mteb/baseline-random-encoder")
    ce = mteb.get_model("mteb/baseline-random-cross-encoder")
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path)
    results_folder = tmp_path / "retrieve_results" / "de"
    de_results = mteb.evaluate(
        de,
        task,
        overwrite_strategy="always",
        prediction_folder=results_folder,
        cache=cache,
    )
    task = task.convert_to_reranking(results_folder, top_k=1)
    assert len(task.dataset["default"]["test"]["top_ranked"]["q1"]) == 1

    ce_results = mteb.evaluate(
        ce,
        task,
        overwrite_strategy="always",
        cache=cache,
    )

    assert (
        de_results[0].scores["test"][0]["ndcg_at_1"]
        == ce_results[0].scores["test"][0]["ndcg_at_1"]
    )


class _MockSparseEncoder(AbsEncoder):
    """Minimal sparse-tensor encoder matching SparseEncoderWrapper output layout."""

    mteb_model_meta = ModelMeta(
        loader=None,
        name="mock/sparse-encoder",
        revision="test",
        release_date=None,
        languages=None,
        n_parameters=None,
        n_embedding_parameters=None,
        memory_usage_mb=None,
        max_tokens=None,
        embed_dim=8,
        license=None,
        open_weights=True,
        public_training_code=None,
        public_training_data=None,
        framework=[],
        similarity_fn_name="dot",
        use_instructions=False,
        training_datasets=None,
        model_type=["sparse"],
    )

    def encode(self, inputs, **kwargs: object):
        rows = []
        for batch in inputs:
            for text in batch["text"]:
                vec = torch.zeros(8, dtype=torch.float32)
                for tok in text.lower().split():
                    vec[sum(ord(ch) for ch in tok) % 8] += 1.0
                rows.append(vec)
        return torch.stack(rows).to_sparse_coo()

    def similarity(self, embeddings1, embeddings2):
        assert embeddings1.is_sparse
        assert embeddings2.is_sparse
        return torch.sparse.mm(embeddings1, embeddings2.t()).to_dense()


def test_two_stage_reranking_sparse_encoder(tmp_path: Path):
    """Sparse COO encoders work end-to-end on convert_to_reranking tasks."""
    sparse_model = _MockSparseEncoder()
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path)
    results_folder = tmp_path / "retrieve_results" / "sparse"

    stage1 = mteb.evaluate(
        sparse_model,
        task,
        overwrite_strategy="always",
        prediction_folder=results_folder,
        cache=cache,
    )
    rerank_task = task.convert_to_reranking(results_folder, top_k=2)

    stage2 = mteb.evaluate(
        sparse_model,
        rerank_task,
        overwrite_strategy="always",
        cache=cache,
    )

    assert (
        stage2[0].scores["test"][0]["ndcg_at_1"]
        == stage1[0].scores["test"][0]["ndcg_at_1"]
    )
