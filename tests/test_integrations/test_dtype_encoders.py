"""test that mteb works with various output types of encoders"""

import logging

import numpy as np
import pytest
import torch
from packaging.version import Version

import mteb
from mteb.abstasks import AbsTask
from mteb.mocks import MOCK_TASK_TEST_GRID_MONOLINGUAL
from mteb.mocks.mock_tasks import (
    MockImageTextPairClassificationTask,
    MockLargeClassificationTask,
)
from tests.mock_models import MockSentenceTransformersbf16Encoder

logging.basicConfig(level=logging.INFO)


@pytest.mark.parametrize(
    "task",
    [*MOCK_TASK_TEST_GRID_MONOLINGUAL, MockImageTextPairClassificationTask()],
    ids=lambda t: t.metadata.name,
)
@pytest.mark.parametrize(
    ("framework", "dtype"),
    [
        pytest.param(
            framework,
            getattr(module, dtype),
            id=f"{framework}-{dtype}",
            marks=pytest.mark.xfail(
                framework == "torch"
                and dtype == "float16"
                and Version(torch.__version__) <= Version("2.5.0"),
                reason="clamp_min_scalar_cpu is not implemented for Half",
            ),
        )
        for framework, module in (("numpy", np), ("torch", torch))
        for dtype in (
            "float64",
            "float32",
            "float16",
            "bfloat16",
            "float8_e4m3fn",
            "float8_e5m2",
            "int8",
            "uint8",
        )
        if hasattr(module, dtype)
    ],
)
def test_encoder_dtype_on_task(
    task: AbsTask, framework: str, dtype: torch.dtype | type[np.generic]
):
    model = mteb.get_model(
        "mteb/baseline-random-encoder", array_framework=framework, dtype=dtype
    )
    mteb.evaluate(model, task, cache=None)


@pytest.mark.parametrize(
    "task", MOCK_TASK_TEST_GRID_MONOLINGUAL, ids=lambda t: t.metadata.name
)
def test_sentence_transformers_bf16_on_task(task: AbsTask):
    mteb.evaluate(MockSentenceTransformersbf16Encoder(), task, cache=None)


@pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"), reason="PyTorch lacks float8_e4m3fn"
)
@pytest.mark.parametrize("cross_validation", [False, True])
def test_float8_classification(cross_validation: bool):
    task = MockLargeClassificationTask()
    if cross_validation:
        task.is_cross_validation = True
        task.train_split = "test"
    model = mteb.get_model(
        "mteb/baseline-random-encoder",
        array_framework="torch",
        dtype=torch.float8_e4m3fn,
    )
    mteb.evaluate(model, task, cache=None)
