"""Tests for the ModelResult class"""

from pathlib import Path

import pandas as pd
import pytest
from pydantic_core import PydanticSerializationError

import mteb
from mteb.models import ModelMeta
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
        model_meta=ModelMeta.create_empty({"name": "mock/model", "revision": "dummy"}),
        task_results=[task_result],
    )


@pytest.mark.parametrize("save_model", [True, False])
def test_serialization_error_preserves_existing_result(
    model_result: ModelResult, tmp_path: Path, save_model: bool
) -> None:
    task = model_result.task_results[0]
    result = model_result if save_model else task
    path = tmp_path / "result.json"
    result.to_disk(path)
    original = path.read_bytes()

    task.scores["train"][0]["custom_metric"] = object()
    with pytest.raises(PydanticSerializationError if save_model else TypeError):
        result.to_disk(path)

    assert path.read_bytes() == original


def test_model_result_identity_round_trip(
    model_result: ModelResult, tmp_path: Path
) -> None:
    meta = mteb.get_model_meta(
        "mteb/baseline-random-encoder", experiment_kwargs={"embed_dim": 10}
    )
    model_result.model_meta = meta
    assert model_result.model_name == meta.name
    assert model_result.model_revision == meta.revision
    assert model_result.experiment_name == "embed_dim_10"

    path = tmp_path / "result.json"
    model_result.to_disk(path)
    restored = ModelResult.from_disk(path)
    assert restored.model_name == meta.name
    assert restored.model_revision == meta.revision
    assert restored.experiment_name == "embed_dim_10"
    assert restored.task_results == model_result.task_results


def test_unnamed_model_result() -> None:
    meta = ModelMeta.create_empty().model_copy(update={"name": None})
    result = ModelResult(model_meta=meta, task_results=[])
    assert result.model_name == result.model_meta.name == "no_model_name/available"
    assert meta.name is None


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


@pytest.mark.parametrize(
    ("aggregation_level", "expected_scores"),
    [("subset", [0.5, 0.6]), ("split", [0.55]), ("task", [0.55])],
)
@pytest.mark.parametrize("output_format", ["wide", "long"])
def test_to_dataframe_keeps_missing_revision(
    model_result: ModelResult,
    aggregation_level: str,
    output_format: str,
    expected_scores: list[float],
) -> None:
    model_result.model_meta = model_result.model_meta.model_copy(
        update={"revision": None}
    )
    df = model_result.to_dataframe(
        aggregation_level=aggregation_level,
        include_model_revision=True,
        format=output_format,
    )

    if output_format == "wide":
        scores = df[(model_result.model_name, None)]
    else:
        assert df["model_revision"].isna().all()
        scores = df["score"]
    assert scores.tolist() == pytest.approx(expected_scores)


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
        model_meta=ModelMeta.create_empty({"name": "mock/model", "revision": "dummy"}),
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


def test_to_dataframe_nulls_partly_evaluated_task() -> None:
    task = mteb.get_task("CataloniaTweetClassification")
    task_result = TaskResult(
        dataset_revision=task.metadata.revision,
        task_name=task.metadata.name,
        mteb_version="2.27.0",
        evaluation_time=1.0,
        scores={
            "validation": [
                {"main_score": 0.4, "hf_subset": "spanish", "languages": ["spa-Latn"]},
                {"main_score": 0.6, "hf_subset": "catalan", "languages": ["cat-Latn"]},
            ],
            # no test/catalan score
            "test": [
                {"main_score": 0.8, "hf_subset": "spanish", "languages": ["spa-Latn"]}
            ],
        },
    )
    model_result = ModelResult(
        model_meta=mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2"),
        task_results=[task_result],
    ).select_tasks([task])

    task_df = model_result.to_dataframe(format="long")
    assert pd.isna(task_df["score"].item())
    split_df = model_result.to_dataframe(aggregation_level="split", format="long")
    split_scores = dict(zip(split_df["split"], split_df["score"], strict=True))
    assert pd.isna(split_scores["test"])
    assert split_scores["validation"] == pytest.approx(0.5)


@pytest.mark.parametrize("output_format", ["wide", "long"])
def test_language_aggregation_counts_repeated_language_once(output_format):
    # "eng-eng" lists English twice; it must not weigh twice in the English mean.
    df = pd.DataFrame(
        {
            "model_name": ["model"] * 2,
            "task_name": ["task"] * 2,
            "split": ["test"] * 2,
            "subset": ["eng-eng", "eng-deu"],
            "language": [["eng-Latn", "eng-Latn"], ["eng-Latn", "deu-Latn"]],
            "score": [0.9, 0.3],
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
    scores = dict(zip(result["language"], result[score_column], strict=True))
    assert scores == pytest.approx({"deu-Latn": 0.3, "eng-Latn": 0.6})
