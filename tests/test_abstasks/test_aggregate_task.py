"""Tests for AbsTaskAggregate"""

import logging
import math

import pytest

import mteb
from mteb.abstasks.aggregate_task_metadata import AggregateTaskMetadata
from mteb.abstasks.aggregated_task import AbsTaskAggregate
from mteb.mocks.mock_tasks import MockAggregatedTask, MockImageClassificationTask
from mteb.results.task_result import TaskResult

logging.basicConfig(level=logging.INFO)


def test_is_aggregate_property_correct():
    tasks = mteb.get_tasks()

    for task in tasks:
        assert task.is_aggregate == isinstance(task, AbsTaskAggregate)


def test_modalities_are_computed_from_tasks():
    metadata = AggregateTaskMetadata(
        name="MockAggregatedImageTask",
        description="An aggregate of image tasks.",
        type="ImageClassification",
        main_score="accuracy",
        eval_splits=["test"],
        tasks=[MockImageClassificationTask()],
    )

    assert metadata.modalities == ["image"]


def test_task_results_to_scores_isolates_splits():
    agg_task = MockAggregatedTask()
    # To test split isolation, the task MUST have at least two splits.
    # MockAggregatedTask only has 'test' by default, so we inject 'dev' for this test
    # using model_copy() so we don't pollute the global mock class metadata for other tests.
    agg_task.metadata = agg_task.metadata.model_copy(
        update={"eval_splits": ("test", "dev")}
    )

    # The aggregate expects results for its inner tasks. We provide both to fully mock a complete aggregate run.
    task1_name = agg_task.tasks[0].metadata.name
    task2_name = agg_task.tasks[1].metadata.name

    mock_task_result_1 = TaskResult(
        dataset_revision="1.0",
        task_name=task1_name,
        mteb_version="1.0",
        scores={
            "test": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.8,
                    agg_task.metadata.main_score: 0.8,
                    "mteb_version": "1.0",
                }
            ],
            "dev": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.5,
                    agg_task.metadata.main_score: 0.5,
                    "mteb_version": "1.0",
                }
            ],
        },
        evaluation_time=1.0,
    )

    mock_task_result_2 = TaskResult(
        dataset_revision="1.0",
        task_name=task2_name,
        mteb_version="1.0",
        scores={
            "test": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.6,
                    agg_task.metadata.main_score: 0.6,
                    "mteb_version": "1.0",
                }
            ],
            "dev": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.3,
                    agg_task.metadata.main_score: 0.3,
                    "mteb_version": "1.0",
                }
            ],
        },
        evaluation_time=1.0,
    )

    scores = agg_task.task_results_to_scores([mock_task_result_1, mock_task_result_2])

    import math

    assert math.isclose(scores["test"]["default"]["main_score"], 0.7)  # (0.8 + 0.6) / 2
    assert math.isclose(scores["dev"]["default"]["main_score"], 0.4)  # (0.5 + 0.3) / 2


def test_task_results_to_scores_uses_selected_subsets():
    # VisualSTS17Eng keeps only "en-en", but "en-de" contains English too
    agg_task = mteb.get_task("VisualSTS17Eng")
    subtask = agg_task.tasks[0]
    langs = subtask.metadata.hf_subsets_to_langscripts
    task_result = TaskResult(
        dataset_revision=subtask.metadata.revision,
        task_name=subtask.metadata.name,
        mteb_version="1.0",
        scores={
            "test": [
                {"hf_subset": subset, "languages": langs[subset], "main_score": score}
                for subset, score in [("en-en", 0.8), ("en-de", 0.4)]
            ]
        },
        evaluation_time=1.0,
    )

    scores = agg_task.task_results_to_scores([task_result])

    assert math.isclose(scores["test"]["default"]["main_score"], 0.8)


def test_aggregate_ignores_extra_tasks():
    agg_task = MockAggregatedTask()

    # Provide the two expected tasks
    task1_name = agg_task.tasks[0].metadata.name
    task2_name = agg_task.tasks[1].metadata.name

    mock_task_result_1 = TaskResult(
        dataset_revision="1.0",
        task_name=task1_name,
        mteb_version="1.0",
        scores={
            "test": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.8,
                    agg_task.metadata.main_score: 0.8,
                    "mteb_version": "1.0",
                }
            ]
        },
        evaluation_time=1.0,
        kg_co2_emissions=0.25,
    )

    mock_task_result_2 = TaskResult(
        dataset_revision="1.0",
        task_name=task2_name,
        mteb_version="1.0",
        scores={
            "test": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.6,
                    agg_task.metadata.main_score: 0.6,
                    "mteb_version": "1.0",
                }
            ]
        },
        evaluation_time=1.0,
        kg_co2_emissions=0.25,
    )

    # Provide an extra rogue task that should be completely ignored
    mock_task_result_extra = TaskResult(
        dataset_revision="1.0",
        task_name="RogueTask",
        mteb_version="1.0",
        scores={
            "test": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 100.0,
                    agg_task.metadata.main_score: 100.0,
                    "mteb_version": "1.0",
                }
            ]
        },
        evaluation_time=1.0,
    )

    results = [mock_task_result_1, mock_task_result_extra, mock_task_result_2]
    scores = agg_task.task_results_to_scores(results)

    # The 100.0 should be ignored, so the average is still (0.8 + 0.6) / 2 = 0.7
    assert math.isclose(scores["test"]["default"]["main_score"], 0.7)

    combined = agg_task.combine_task_results(results)
    assert combined.evaluation_time == 2.0
    assert combined.kg_co2_emissions == 0.5


def test_task_results_to_scores_raises_on_missing_tasks():
    agg_task = MockAggregatedTask()
    agg_task.metadata = agg_task.metadata.model_copy(
        update={"eval_splits": ("test", "dev")}
    )

    # Provide ONLY one of the two expected tasks
    task1_name = agg_task.tasks[0].metadata.name

    mock_task_result_1 = TaskResult(
        dataset_revision="1.0",
        task_name=task1_name,
        mteb_version="1.0",
        scores={
            "test": [
                {
                    "hf_subset": "default",
                    "languages": ["eng-Latn"],
                    "main_score": 0.8,
                    agg_task.metadata.main_score: 0.8,
                    "mteb_version": "1.0",
                }
            ]
        },
        evaluation_time=1.0,
    )

    # It should return a dictionary with main_score: None indicating missing tasks
    scores = agg_task.task_results_to_scores([mock_task_result_1])
    assert scores["test"]["default"]["main_score"] is None
    assert scores["test"]["default"][agg_task.metadata.main_score] is None
    assert scores["dev"]["default"]["main_score"] is None
    assert scores["dev"]["default"][agg_task.metadata.main_score] is None


@pytest.mark.parametrize(
    ("co2", "evaluation_time", "expected_co2", "expected_evaluation_time"),
    [
        ((0.5, 0.25), (1.0, 2.0), 0.75, 3.0),
        ((0.0, 0.25), (0.0, 2.0), 0.25, 2.0),
        ((0.0, 0.0), (0.0, 0.0), 0.0, 0.0),
        ((None, 0.25), (None, 2.0), math.nan, math.nan),
    ],
)
def test_combine_task_results_keeps_zero_emissions_and_runtime(
    co2, evaluation_time, expected_co2, expected_evaluation_time
):
    agg_task = MockAggregatedTask()
    task_results = [
        TaskResult(
            dataset_revision="1.0",
            task_name=task.metadata.name,
            mteb_version="1.0",
            scores={
                "test": [
                    {
                        "hf_subset": "default",
                        "languages": ["eng-Latn"],
                        "main_score": 0.8,
                    }
                ]
            },
            evaluation_time=t,
            kg_co2_emissions=c,
        )
        for task, c, t in zip(agg_task.tasks, co2, evaluation_time, strict=True)
    ]

    combined = agg_task.combine_task_results(task_results)

    for actual, expected in [
        (combined.kg_co2_emissions, expected_co2),
        (combined.evaluation_time, expected_evaluation_time),
    ]:
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert actual == pytest.approx(expected)
