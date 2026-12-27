from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks.mock_tasks import (
    MockAny2AnyRetrievalT2ITask,
    MockBitextMiningTask,
    MockPairClassificationTask,
    MockRerankingTask,
    MockRetrievalTask,
)
from mteb.models import SearchEncoderWrapper
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.hybrid_wrappers import HybridSearch
from mteb.models.models_protocols import EncoderProtocol, SearchProtocol
from mteb.similarity_functions import max_sim, pairwise_max_sim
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


def _dot(embeddings1, embeddings2) -> torch.Tensor:
    return (
        torch.as_tensor(embeddings1).to_dense()
        @ torch.as_tensor(embeddings2).to_dense().T
    )


@pytest.mark.parametrize(
    ("make_array", "similarity"),
    [
        pytest.param(np.asarray, _dot, id="numpy"),
        pytest.param(torch.tensor, _dot, id="torch"),
        pytest.param(
            lambda rows: torch.tensor(rows).to_sparse_coo(), _dot, id="sparse"
        ),
        pytest.param(
            # every other row gets a zero token, so that rows have different lengths
            lambda rows: [
                torch.tensor([row] + [[0.0, 0.0]] * (i % 2))
                for i, row in enumerate(rows)
            ],
            max_sim,
            id="multi-vector",
        ),
    ],
)
def test_repeated_documents_encoded_once_when_reranking(make_array, similarity):
    vectors = {
        "q0": [1.0, 0.0],
        "q1": [0.0, 1.0],
        "apple": [0.8, 0.6],
        "fruit apple": [0.6, 0.8],
        "a b c": [0.0, 1.0],
    }
    encoded_documents = []

    class CountingEncoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any):
            texts = [text for batch in inputs for text in batch["text"]]
            if kwargs["prompt_type"] == PromptType.document:
                encoded_documents.append(texts)
            return make_array([vectors[text] for text in texts])

        def similarity(self, embeddings1, embeddings2):
            return similarity(embeddings1, embeddings2)

    # d1 repeats d0. d3 and d4 join to the same text, but their titles differ, and some
    # models read the title on its own.
    corpus = Dataset.from_dict(
        {
            "id": ["d0", "d1", "d2", "d3", "d4"],
            "title": ["", "", "fruit", "a", "a b"],
            "text": ["apple", "apple", "apple", "b c", "c"],
        }
    )
    queries = Dataset.from_dict({"id": ["q0", "q1"], "text": ["q0", "q1"]})
    top_ranked = {"q0": ["d0", "d1", "d2", "d3"], "q1": ["d4", "d1", "d3"]}
    model = SearchEncoderWrapper(CountingEncoder())
    split = {
        "task_metadata": MockRerankingTask().metadata,
        "hf_split": "test",
        "hf_subset": "default",
    }
    encode_kwargs = {"batch_size": 2}

    model.index(corpus, encode_kwargs=encode_kwargs, **split)
    results = model.search(
        queries,
        top_ranked=top_ranked,
        top_k=10,
        encode_kwargs=encode_kwargs,
        **split,
    )

    assert encoded_documents == [["apple", "fruit apple", "a b c", "a b c"]]
    assert results["q0"] == pytest.approx({"d0": 0.8, "d1": 0.8, "d2": 0.6, "d3": 0.0})
    assert results["q1"] == pytest.approx({"d4": 1.0, "d1": 0.6, "d3": 1.0})


@pytest.mark.parametrize(
    "task", [MockRetrievalTask(), MockRerankingTask(), MockAny2AnyRetrievalT2ITask()]
)
@pytest.mark.parametrize("use_encoder", [False, True], ids=["custom-search", "encoder"])
def test_repeated_queries_with_variable_length_embeddings(task, use_encoder, tmp_path):
    baseline = mteb.get_model("mteb/baseline-random-colbert", num_tokens=(3, 12))
    assert isinstance(baseline, SearchProtocol)
    assert not isinstance(baseline, EncoderProtocol)

    class RandomMultiVectorEncoder:
        mteb_model_meta = baseline.mteb_model_meta

        def encode(self, inputs: DataLoader, **kwargs: Any):
            return baseline._encode(inputs)

        @staticmethod
        def similarity(embeddings1, embeddings2) -> torch.Tensor:
            return max_sim(embeddings1, embeddings2)

        @staticmethod
        def similarity_pairwise(embeddings1, embeddings2) -> torch.Tensor:
            return pairwise_max_sim(embeddings1, embeddings2)

    model = RandomMultiVectorEncoder() if use_encoder else baseline
    task.load_data()
    split = task.dataset["default"]["test"]
    queries = split["queries"]
    first = queries[0]
    split["queries"] = queries.add_item({**first, "id": "duplicate"})
    split["relevant_docs"]["duplicate"] = split["relevant_docs"][first["id"]]
    if split["top_ranked"] is not None:
        split["top_ranked"]["duplicate"] = split["top_ranked"][first["id"]]

    mteb.evaluate(
        model,
        task,
        cache=None,
        co2_tracker=False,
        prediction_folder=tmp_path,
    )
    predictions = json.loads(task._predictions_path(tmp_path).read_text())["default"][
        "test"
    ]
    assert predictions["duplicate"] == predictions[first["id"]]
