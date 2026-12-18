from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks.mock_tasks import (
    MockBitextMiningTask,
    MockPairClassificationTask,
    MockRetrievalTask,
)
from mteb.models import SearchEncoderWrapper
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.hybrid_wrappers import HybridSearch
from mteb.models.models_protocols import EncoderProtocol
from mteb.types import PromptType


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


@pytest.mark.parametrize(
    ("query_prompt_type", "document_prompt_type"),
    [
        (PromptType.query, PromptType.document),  # default
        (PromptType.query, PromptType.query),  # symmetric
        (None, None),  # no prompt type
    ],
)
def test_retrieval_task_prompt_types_passed_to_encoder(
    query_prompt_type: PromptType | None, document_prompt_type: PromptType | None
):
    """Queries and documents are encoded with the prompt types set on the task."""
    prompt_types = set()

    class MockEncoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any) -> np.ndarray:
            prompt_types.add(kwargs.get("prompt_type"))
            return np.ones((len(inputs.dataset), 10))

    task = MockRetrievalTask()
    task.query_prompt_type = query_prompt_type
    task.document_prompt_type = document_prompt_type
    mteb.evaluate(MockEncoder(), task, cache=None, co2_tracker=False)

    assert prompt_types == {query_prompt_type, document_prompt_type}


def test_retrieval_task_prompt_types_passed_to_hybrid_search():
    """Hybrid search forwards the task's prompt types to its sub-models."""
    prompt_types = set()

    class MockEncoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any) -> np.ndarray:
            prompt_types.add(kwargs.get("prompt_type"))
            return np.ones((len(inputs.dataset), 10))

    task = MockRetrievalTask()
    task.query_prompt_type = None
    task.document_prompt_type = None
    model = HybridSearch([MockEncoder(), MockEncoder()])
    mteb.evaluate(model, task, cache=None, co2_tracker=False)

    assert prompt_types == {None}


@pytest.mark.parametrize(
    "make_array",
    [
        pytest.param(np.asarray, id="numpy"),
        pytest.param(torch.tensor, id="torch"),
        pytest.param(lambda rows: torch.tensor(rows).to_sparse_coo(), id="sparse"),
    ],
)
def test_repeated_query_texts_encoded_once(make_array):
    vectors = {
        "a x": [1.0, 0.0],
        "b x": [0.6, 0.8],
        "a y": [0.0, 1.0],
        "document 0": [1.0, 0.0],
        "document 1": [0.0, 1.0],
    }
    encoded_queries = []

    class CountingEncoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any):
            texts = [text for batch in inputs for text in batch["text"]]
            if kwargs["prompt_type"] == PromptType.query:
                encoded_queries.append(texts)
            return make_array([vectors[text] for text in texts])

        def similarity(self, embeddings1, embeddings2):
            return (
                torch.as_tensor(embeddings1).to_dense()
                @ torch.as_tensor(embeddings2).to_dense().T
            )

    task_metadata = MockRetrievalTask().metadata
    corpus = Dataset.from_dict(
        {"id": ["d0", "d1"], "text": ["document 0", "document 1"]}
    )
    queries = Dataset.from_dict(
        {
            "id": ["q0", "q1", "q2", "q3", "q4"],
            "text": ["a", "b", "a", "a", "b"],
            "instruction": ["x", "x", "x", "y", "x"],
        }
    )
    model = SearchEncoderWrapper(CountingEncoder())
    split = {"task_metadata": task_metadata, "hf_split": "test", "hf_subset": "default"}
    encode_kwargs = {"batch_size": 2}

    def search(queries):
        model.index(corpus, encode_kwargs=encode_kwargs, **split)
        return model.search(queries, top_k=2, encode_kwargs=encode_kwargs, **split)

    results = search(queries)
    assert encoded_queries == [["a x", "b x", "a y"]]

    # One query at a time, so that no text repeats
    for row, query_id in enumerate(queries["id"]):
        assert search(queries.select([row])) == {query_id: results[query_id]}


@pytest.mark.parametrize("chunk_size", [1, 3])
def test_optional_document_images_share_one_ranking(chunk_size: int) -> None:
    image = pytest.importorskip("PIL.Image").new("RGB", (32, 32), "grey")
    vectors = {"query": 1.0, "first": 0.2, "second": 0.9, "third": 0.6}
    seen = {}

    class Encoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any) -> np.ndarray:
            texts = [text for batch in inputs for text in batch["text"]]
            for text in texts:
                seen[text] = "image" in inputs.dataset.features
            return np.array([[vectors[text]] for text in texts])

        def similarity(self, embeddings1, embeddings2):
            return torch.as_tensor(embeddings1 @ embeddings2.T)

    task_metadata = MockRetrievalTask().metadata.model_copy(
        update={"category": "t2it", "modalities": ["text", "image"]}
    )
    corpus = Dataset.from_dict(
        {
            "id": ["a", "b", "c"],
            "text": ["first", "second", "third"],
            "image": [image, None, image],
        }
    ).select([1, 2, 0])
    queries = Dataset.from_dict({"id": ["q"], "text": ["query"]})
    model = SearchEncoderWrapper(Encoder(), corpus_chunk_size=chunk_size)
    args = {
        "task_metadata": task_metadata,
        "hf_split": "test",
        "hf_subset": "default",
        "encode_kwargs": {"batch_size": 3},
    }
    model.index(corpus, **args)
    scores = model.search(queries, top_k=2, **args)
    assert seen == {"query": False, "first": True, "second": False, "third": True}
    assert scores["q"] == {"b": 0.9, "c": 0.6}
