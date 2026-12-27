from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from PIL import Image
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


def test_repeated_query_images_encoded_once():
    encoded_queries = []

    class CountingEncoder(AbsEncoder):
        def encode(self, inputs: DataLoader, **kwargs: Any):
            if kwargs["prompt_type"] == PromptType.document:
                texts = [text for batch in inputs for text in batch["text"]]
                return np.asarray([[text == "red", text == "blue"] for text in texts])
            images = [image for batch in inputs for image in batch["image"]]
            encoded_queries.append(len(images))
            return np.asarray([image.getpixel((0, 0)) for image in images])[:, [0, 2]]

    red, blue = (Image.new("RGB", (4, 4), color) for color in ("red", "blue"))
    task_metadata = MockRetrievalTask().metadata.model_copy(
        update={"category": "i2t", "modalities": ["image", "text"]}
    )
    model = SearchEncoderWrapper(CountingEncoder())
    split = {"task_metadata": task_metadata, "hf_split": "test", "hf_subset": "default"}
    encode_kwargs = {"batch_size": 2}
    corpus = Dataset.from_dict({"id": ["r", "b"], "text": ["red", "blue"]})
    queries = Dataset.from_dict(
        {
            "id": ["q0", "q1", "q2", "q3"],
            "image": [red, blue, red, blue],
            # Dropped by _prepare_dataset for an i2t query; must not prevent deduplication.
            "text": ["unused0", "unused1", "unused2", "unused3"],
        }
    )

    model.index(corpus, encode_kwargs=encode_kwargs, **split)
    results = model.search(queries, top_k=1, encode_kwargs=encode_kwargs, **split)

    assert encoded_queries == [2]
    assert [list(results[q]) for q in queries["id"]] == [["r"], ["b"], ["r"], ["b"]]


def test_unique_rows_edge_cases():
    from datasets import Features
    from datasets import Image as ImageFeature

    from mteb._create_dataloaders import _unique_rows

    red = Image.new("RGB", (4, 4), "red")

    # Identical images with different texts stay distinct; identical pairs collapse.
    mixed = Dataset.from_dict(
        {"image": [red, red, red], "text": ["first", "second", "first"]}
    )
    assert _unique_rows(mixed) == ([0, 1], [0, 1, 0])

    # Path-only media, nulls, and raw bytes matching repr(None) stay distinct;
    # identical embedded media bytes collapse even when paths differ.
    media = Dataset.from_dict(
        {
            "media": [
                {"bytes": None, "path": "a.png"},
                {"bytes": None, "path": "b.png"},
                {"bytes": None, "path": "a.png"},
                None,
                {"bytes": b"None", "path": "x.png"},
                {"bytes": b"None", "path": "y.png"},
            ]
        },
        features=Features({"media": ImageFeature()}),
    )
    assert _unique_rows(media) == ([0, 1, 3, 4], [0, 1, 0, 2, 3, 3])

    # Non-media structs with `bytes` and `path` fields are not collapsed on `bytes` alone.
    structs = Dataset.from_dict(
        {"item": [{"bytes": b"a", "path": 1}, {"bytes": b"a", "path": 2}]}
    )
    assert _unique_rows(structs) == ([0, 1], [0, 1])

    empty = Dataset.from_dict({"text": []})
    assert _unique_rows(empty) == ([], [])
