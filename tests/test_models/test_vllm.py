from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import mteb
from mteb import AbsTask
from mteb._create_dataloaders import _create_dataloader_from_texts
from mteb.mocks.mock_tasks import MockRerankingTask, MockRetrievalTask
from mteb.models.vllm_wrapper import VllmCrossEncoderWrapper, VllmEncoderWrapper
from mteb.types import PromptType


@pytest.mark.parametrize("model_name", ["cross-encoder/ms-marco-TinyBERT-L2-v2"])
@pytest.mark.parametrize("task", [MockRerankingTask()])
def test_vllm_cross_encoder(task: AbsTask, model_name: str, tmp_path: Path):
    pytest.importorskip("vllm", reason="vllm not installed")

    model = VllmCrossEncoderWrapper(model_name)
    mteb.evaluate(model, task, cache=None)


@pytest.mark.parametrize("model_name", ["sentence-transformers/all-MiniLM-L6-v2"])
@pytest.mark.parametrize("task", [MockRerankingTask()])
def test_vllm_encoder(task: AbsTask, model_name: str, tmp_path: Path):
    pytest.importorskip("vllm", reason="vllm not installed")

    model = VllmEncoderWrapper(model_name)
    mteb.evaluate(model, task, cache=None)


class _RecordingLLM:
    """Stands in for `vllm.LLM`, recording the texts sent to `encode`."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, prompts: list[str], **kwargs: Any) -> list[SimpleNamespace]:
        self.texts.extend(prompts)
        return [
            SimpleNamespace(outputs=SimpleNamespace(data=torch.zeros(2)))
            for _ in prompts
        ]


@pytest.mark.parametrize(
    ("prompt_type", "expected_prefix"),
    [(PromptType.query, "query: "), (PromptType.document, "passage: ")],
)
def test_vllm_encoder_applies_static_prompts(
    prompt_type: PromptType, expected_prefix: str
):
    # skip VllmWrapperBase.__init__, which needs vllm and a GPU
    model = VllmEncoderWrapper.__new__(VllmEncoderWrapper)
    model.prompts_dict = {"query": "query: ", "document": "passage: "}
    model.use_instructions = False
    model.instruction_template = None
    model.apply_instruction_to_passages = True
    model.llm = _RecordingLLM()

    model.encode(
        _create_dataloader_from_texts(["a text"]),
        task_metadata=MockRetrievalTask.metadata,
        hf_split="test",
        hf_subset="default",
        prompt_type=prompt_type,
    )

    assert model.llm.texts == [f"{expected_prefix}a text"]
