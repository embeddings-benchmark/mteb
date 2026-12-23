from __future__ import annotations

import typing
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

from mteb.abstasks.task_metadata import SimplifiedTaskType, TaskMetadata
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.jina_models import (
    _SIMPLIFIED_TO_JINA_TASK,
    JinaV5OmniWrapper,
    _video_frames_to_channels_last,
    jina_embeddings_v5_omni_small,
)
from mteb.types import PromptType
from tests.mock_models import MockSentenceTransformer

_VARIANT_MAP = {
    "Retrieval": "retrieval",
    "Clustering": "clustering",
    "STS": "text-matching",
    "PairClassification": "text-matching",
    "Classification": "classification",
}


class CapturingModel(MockSentenceTransformer):
    """Records encode kwargs for assertion."""

    def __init__(self):
        super().__init__()
        self.captured: list[dict] = []

    def encode(self, inputs, **kwargs: Any):
        self.captured.append(
            {
                "inputs": inputs,
                "task": kwargs.get("task"),
                "prompt": kwargs.get("prompt"),
            }
        )
        return super().encode(inputs, **kwargs)

    truncate_dim = None

    def __getitem__(self, idx: int) -> SimpleNamespace:
        """Module 0 of the real model: text-only batches use its text encode."""

        def text_encode(texts, task, prompt_name, **kwargs: Any):
            prompt = "Query: " if prompt_name == "query" else "Document: "
            return self.encode(texts, task=task, prompt=prompt)

        return SimpleNamespace(
            max_seq_length=8192, model=SimpleNamespace(encode=text_encode)
        )


def _make_wrapper(model_prompts=_VARIANT_MAP) -> JinaV5OmniWrapper:
    return JinaV5OmniWrapper(model=CapturingModel(), model_prompts=model_prompts)


def _task(task_type: str) -> TaskMetadata:
    meta = MockRetrievalTask.metadata.model_copy()
    meta.type = task_type
    return meta


def _encode(wrapper: JinaV5OmniWrapper, prompt_type: PromptType, task_type: str):
    wrapper.encode(
        DataLoader(Dataset.from_dict({"text": ["text"]})),
        task_metadata=_task(task_type),
        hf_split="test",
        hf_subset="default",
        prompt_type=prompt_type,
    )


def _omni_prompts() -> dict:
    return jina_embeddings_v5_omni_small.loader_kwargs["model_prompts"]


@pytest.mark.parametrize(
    ("prompt_type", "task_type", "expected_task", "expected_prompt"),
    [
        (PromptType.query, "Retrieval", "retrieval", "Query: "),
        (PromptType.document, "Retrieval", "retrieval", "Document: "),
        # Text tasks: all adapters now use prefix (trained with prefix)
        (PromptType.document, "Clustering", "clustering", "Document: "),
        (PromptType.query, "STS", "text-matching", "Query: "),
        (PromptType.document, "Classification", "classification", "Document: "),
        (PromptType.query, "PairClassification", "text-matching", "Query: "),
    ],
)
def test_prefix_by_task_type(prompt_type, task_type, expected_task, expected_prompt):
    wrapper = _make_wrapper()
    _encode(wrapper, prompt_type, task_type)
    assert wrapper.model.captured[-1]["task"] == expected_task
    assert wrapper.model.captured[-1]["prompt"] == expected_prompt


@pytest.mark.parametrize(
    ("prompt_type", "task_type", "expected_task", "expected_prompt"),
    [
        (PromptType.query, "Any2AnyRetrieval", "retrieval", "Query: "),
        # Text-input paths always get prefix regardless of task type label
        (PromptType.document, "ImageClustering", "clustering", "Document: "),
        (PromptType.query, "VisualSTS(eng)", "text-matching", "Query: "),
        (PromptType.query, "AudioPairClassification", "text-matching", "Query: "),
    ],
)
def test_simplified_fallback(prompt_type, task_type, expected_task, expected_prompt):
    """Simplified task types fall back to the _SIMPLIFIED_TO_JINA_TASK map."""
    wrapper = _make_wrapper(model_prompts={})
    _encode(wrapper, prompt_type, task_type)
    assert wrapper.model.captured[-1]["task"] == expected_task
    assert wrapper.model.captured[-1]["prompt"] == expected_prompt


@pytest.mark.parametrize(
    ("prompt_type", "task_type", "expected_task", "expected_prompt"),
    [
        (PromptType.query, "ImageClassification", "retrieval", "Query: "),
        (PromptType.query, "AudioClassification", "retrieval", "Query: "),
        (PromptType.query, "ZeroShotClassification", "retrieval", "Query: "),
        # Text-input paths always get prefix
        (PromptType.document, "Compositionality", "clustering", "Document: "),
        (PromptType.query, "AudioPairClassification", "retrieval", "Query: "),
        (PromptType.document, "ImageClustering", "text-matching", "Document: "),
    ],
)
def test_omni_overrides(prompt_type, task_type, expected_task, expected_prompt):
    """Omni model_prompts overrides route specific task types correctly."""
    wrapper = _make_wrapper(model_prompts=_omni_prompts())
    _encode(wrapper, prompt_type, task_type)
    assert wrapper.model.captured[-1]["task"] == expected_task
    assert wrapper.model.captured[-1]["prompt"] == expected_prompt


def test_video_channels_first_tensor_converted_to_channels_last():
    """torchcodec yields (T, C, H, W) uint8 frames; the HF remote code only
    detects channels-last video and would otherwise embed str(tensor) as text."""
    chw = torch.randint(0, 255, (8, 3, 64, 96), dtype=torch.uint8)
    out = _video_frames_to_channels_last(chw)
    assert isinstance(out, np.ndarray)
    assert out.shape == (8, 64, 96, 3)
    assert np.array_equal(out, chw.permute(0, 2, 3, 1).numpy())


def test_video_channels_last_input_passes_through_unchanged():
    hwc = np.random.default_rng(0).integers(0, 255, (8, 64, 96, 3), dtype=np.uint8)
    assert _video_frames_to_channels_last(hwc) is hwc
    path = "/data/video.mp4"
    assert _video_frames_to_channels_last(path) is path


def test_simplified_to_jina_task_covers_all_simplified_types():
    """Every SimplifiedTaskType must have a Jina LoRA mapping."""
    expected = set(typing.get_args(SimplifiedTaskType))
    missing = expected - set(_SIMPLIFIED_TO_JINA_TASK.keys())
    assert not missing, (
        f"Missing entries in _SIMPLIFIED_TO_JINA_TASK: {missing}. "
        "Add them to keep routing in sync with mteb SimplifiedTaskType."
    )
