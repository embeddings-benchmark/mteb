"""Tests for the ModelResult class"""

import pandas as pd
import pytest

import mteb
from mteb.results import ModelResult, TaskResult
from mteb.results.model_result import _aggregate_and_pivot

pytestmark = pytest.mark.core


@pytest.fixture
def model_result() -> ModelResult:
    task_result = TaskResult(
        dataset_revision="1.0",
        task_name="BornholmBitextMining",  # just dummy results
        mteb_version="1.0.0",
        evaluation_time=100,
        scores={
            "train": [
                {
                    "main_score": 0.5,
                    "hf_subset": "en-de",
                    "languages": ["eng-Latn", "deu-Latn"],
                },
                {
                    "main_score": 0.6,
                    "hf_subset": "en-fr",
                    "languages": ["eng-Latn", "fra-Latn"],
                },
            ]
        },
    )

    return ModelResult(
        model_name="mock_model",
        model_revision="dummy",
        task_results=[task_result],
    )


def test_indexing(model_result: ModelResult) -> None:
    res = model_result[0]
    assert isinstance(res, TaskResult), (
        "indexing into the list should return a ModelResult"
    )


def test_utility_properties(
    model_result: ModelResult,
) -> None:
    mr = model_result
    assert isinstance(mr.task_names, list)
    assert isinstance(mr.task_names[0], str)
    assert isinstance(mr.languages, list)
    assert isinstance(mr.languages[0], str)
    assert "eng" in mr.languages  # known from mock data
    assert isinstance(mr.task_types, list)
    assert isinstance(mr.task_types[0], str)
    assert isinstance(mr.domains, list)
    assert isinstance(mr.domains[0], str)


def test_select_tasks(
    model_result: ModelResult,
) -> None:
    tasks = [mteb.get_task("BornholmBitextMining")]
    mr = model_result.select_tasks(tasks=tasks)
    task_names = mr.task_names
    assert isinstance(task_names, list)
    assert len(task_names) == 1
    assert task_names[0] == "BornholmBitextMining"


def test_to_dataframe(
    model_result: ModelResult,
) -> None:
    mr = model_result
    required_columns = [
        "model_name",
        "task_name",
        "task_name",
        "score",
        "subset",
        "split",
    ]
    t1 = mr.to_dataframe(aggregation_level="subset", format="long")
    assert isinstance(t1, pd.DataFrame)
    assert all(col in t1.columns for col in required_columns), "Columns are missing"
    assert t1.shape[0] > 0, "Results table is empty"

    t2 = mr.to_dataframe(aggregation_level="split", format="long")
    assert all(
        col in t2.columns
        for col in required_columns
        if col not in ["subset"]  # noqa: PLR6201
    ), "Columns are missing"
    assert "subset" not in t2.columns, "Subset column should not be present"
    assert t1.shape[0] >= t2.shape[0], (
        "Aggregation level 'split' should have more rows than 'subset'"
    )

    t3 = mr.to_dataframe(aggregation_level="task", format="long")
    assert all(
        col in t3.columns
        for col in required_columns
        if col not in ["subset", "split"]  # noqa: PLR6201
    ), "Columns are missing"
    assert "subset" not in t3.columns, "Subset column should not be present"
    assert "split" not in t3.columns, "Split column should not be present"
    assert t2.shape[0] >= t3.shape[0], (
        "Aggregation level 'task' should have more rows than 'split'"
    )

    t4_wide = mr.to_dataframe(aggregation_level="task", format="wide")
    t4_long = mr.to_dataframe(aggregation_level="task", format="long")
    assert isinstance(t4_wide, pd.DataFrame)

    # we know it is only one task
    assert t4_wide[mr.model_name].tolist()[0] == t4_long["score"][0], (
        "The scores in wide and long format should be the same"
    )


def test_modalities_from_task_results() -> None:
    def task_result(task_name: str) -> TaskResult:
        return TaskResult(
            dataset_revision="1.0",
            task_name=task_name,
            mteb_version="1.0.0",
            evaluation_time=1,
            scores={
                "test": [
                    {
                        "main_score": 0.5,
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                    }
                ]
            },
        )

    mr = ModelResult(
        model_name="mock_model",
        model_revision="dummy",
        task_results=[
            task_result("CIFAR10ZeroShot"),
            task_result("Banking77Classification"),
        ],
    )

    assert sorted(mr.modalities) == ["image", "text"]
    assert mr._filter_tasks(modalities=["image"]).task_names == ["CIFAR10ZeroShot"]
    assert mr._filter_tasks(modalities=["text"]).task_names == [
        "CIFAR10ZeroShot",
        "Banking77Classification",
    ]


@pytest.mark.parametrize("output_format", ["wide", "long"])
def test_language_aggregation_weighs_tasks_equally(output_format):
    # One task has three cells in the language, the other has one.
    df = pd.DataFrame(
        {
            "model_name": ["model"] * 4,
            "task_name": ["many_cells"] * 3 + ["one_cell"],
            "split": ["train", "validation", "test", "test"],
            "subset": ["default"] * 4,
            "language": [["eng-Latn"]] * 4,
            "score": [0.9, 0.9, 0.9, 0.1],
        }
    )
    result = _aggregate_and_pivot(
        df,
        columns=["model_name"],
        aggregation_level="language",
        output_format=output_format,
        aggregation_fn=None,
    )
    score_column = "model" if output_format == "wide" else "score"
    assert result[score_column].tolist() == pytest.approx([0.5])


@pytest.mark.parametrize("aggregation_fn", [None, "sum"])
def test_language_aggregation_leaves_out_partly_run_tasks(aggregation_fn):
    # "partial" skipped the French subset of "multilingual".
    df = pd.DataFrame(
        {
            "model_name": ["full"] * 3 + ["partial"] * 2,
            "task_name": ["multilingual", "multilingual", "other"]
            + ["multilingual", "other"],
            "split": ["test"] * 5,
            "subset": ["en", "fr", "default", "en", "default"],
            "language": [["eng-Latn"], ["fra-Latn"]] + [["eng-Latn"]] * 3,
            "score": [0.6, 0.6, 0.6, 1.0, 0.2],
        }
    ).astype({"model_name": "category", "task_name": "category"})
    result = _aggregate_and_pivot(
        df,
        columns=["model_name"],
        aggregation_level="language",
        output_format="long",
        aggregation_fn=aggregation_fn,
    )
    english = result[result["language"] == "eng-Latn"]
    scores = dict(zip(english["model_name"], english["score"], strict=True))
    full = 1.2 if aggregation_fn == "sum" else 0.6
    assert scores == pytest.approx({"full": full, "partial": 0.2})
