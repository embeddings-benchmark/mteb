from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader, TensorDataset

import mteb
from mteb.abstasks import AbsTask
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.mocks.mock_tasks import (
    MockBitextMiningTask,
    MockMultiChoiceTask,
    MockPairClassificationTask,
    MockRetrievalTask,
)
from mteb.models import ModalityFilterWrapper, SearchEncoderWrapper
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


def test_modality_filter_wrapper():
    class MockMultimodalRetrievalTask(MockMultiChoiceTask):
        metadata = MockMultiChoiceTask.metadata.model_copy(update={"category": "it2it"})

        def load_data(self, **kwargs: Any) -> None:
            self.dataset = {
                "default": {
                    "test": RetrievalSplitData(
                        queries=Dataset.from_dict(
                            {
                                "id": ["q1", "q2"],
                                "image": [1, 2],
                                "text": ["first query", "second query"],
                            }
                        ),
                        corpus=Dataset.from_dict(
                            {
                                "id": ["d1", "d2"],
                                "image": [1, 2],
                                "text": ["first document", "second document"],
                            }
                        ),
                        relevant_docs={"q1": {"d1": 1}, "q2": {"d2": 1}},
                        top_ranked=None,
                    )
                }
            }
            self.data_loaded = True

    seen_columns = {}
    seen_inputs = {}
    model = mteb.get_model("mteb/baseline-random-encoder")

    def encode(inputs: DataLoader, **kwargs: Any) -> np.ndarray:
        prompt_type = kwargs["prompt_type"]
        seen_inputs[prompt_type] = inputs
        if hasattr(inputs.dataset, "column_names"):
            seen_columns[prompt_type] = set(inputs.dataset.column_names)
        return np.ones((len(inputs.dataset), 10))

    model.encode = encode
    wrapper = ModalityFilterWrapper(
        model,
        corpus_modalities=["text"],
        query_modalities=["text", "image"],
    )
    mteb.evaluate(wrapper, MockMultimodalRetrievalTask(), cache=None, co2_tracker=False)

    assert "text" in seen_columns[PromptType.query]
    assert "image" in seen_columns[PromptType.query]
    assert "text" in seen_columns[PromptType.document]
    assert "image" not in seen_columns[PromptType.document]
    assert wrapper.mteb_model_meta.experiment_kwargs["corpus_modalities"] == ["text"]
    assert wrapper.mteb_model_meta.experiment_kwargs["query_modalities"] == [
        "image",
        "text",
    ]

    plain_loader = DataLoader(TensorDataset(torch.ones((1, 1))))
    ModalityFilterWrapper(model, modalities=["text", "image"]).encode(
        plain_loader,
        task_metadata=MockMultimodalRetrievalTask.metadata,
        hf_split="test",
        hf_subset="default",
    )
    assert seen_inputs[None] is plain_loader

    with pytest.raises(ValueError, match="selection.*available columns.*id"):
        ModalityFilterWrapper(model, modalities=["text", "image"]).encode(
            DataLoader(Dataset.from_dict({"id": ["d1"]})),
            task_metadata=MockMultimodalRetrievalTask.metadata,
            hf_split="test",
            hf_subset="default",
        )

    unseparated_task = MockMultimodalRetrievalTask()
    unseparated_task.query_prompt_type = None
    with pytest.raises(ValueError, match="does not separate queries and documents"):
        mteb.evaluate(
            ModalityFilterWrapper(model, query_modalities=["text"]),
            unseparated_task,
            cache=None,
            co2_tracker=False,
        )

    with pytest.raises(ValueError, match="selection.*text.*available columns.*image"):
        ModalityFilterWrapper(model, corpus_modalities=["text"]).encode(
            DataLoader(Dataset.from_dict({"id": ["d1"], "image": [1]})),
            task_metadata=MockMultimodalRetrievalTask.metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=PromptType.document,
        )


def test_modality_filter_wrapper_rejects_unsupported_model_modality():
    model = mteb.get_model("mteb/baseline-random-encoder")
    model.mteb_model_meta = model.mteb_model_meta.model_copy(
        update={"modalities": ["text"]}
    )

    with pytest.raises(ValueError, match="Unsupported modalities.*image"):
        ModalityFilterWrapper(model, modalities=["image"])
