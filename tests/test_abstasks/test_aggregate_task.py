"""Tests for AbsTaskAggregate"""

import logging
import math

import mteb
from mteb.abstasks.aggregated_task import AbsTaskAggregate
from mteb.mocks.mock_tasks import MockAggregatedTask
from mteb.results.task_result import TaskResult

logging.basicConfig(level=logging.INFO)


def test_is_aggregate_property_correct():
    tasks = mteb.get_tasks()

    for task in tasks:
        assert task.is_aggregate == isinstance(task, AbsTaskAggregate)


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


def test_task_results_to_scores_ignores_extra_tasks():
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

    scores = agg_task.task_results_to_scores(
        [mock_task_result_1, mock_task_result_extra, mock_task_result_2]
    )

    # The 100.0 should be ignored, so the average is still (0.8 + 0.6) / 2 = 0.7
    assert math.isclose(scores["test"]["default"]["main_score"], 0.7)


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


def test_eval_langs_follow_selected_subsets():
    # both aggregates select different subsets of the same child task
    english = mteb.get_task("VisualSTS-b-Eng")
    multilingual = mteb.get_task("VisualSTS-b-Multilingual")

    assert english.metadata.eval_langs == ["eng-Latn"]
    assert sorted(multilingual.metadata.eval_langs) == [
        "cmn-Hans",
        "deu-Latn",
        "fra-Latn",
        "ita-Latn",
        "nld-Latn",
        "pol-Latn",
        "por-Latn",
        "rus-Cyrl",
        "spa-Latn",
    ]
