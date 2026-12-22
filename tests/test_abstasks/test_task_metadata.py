"""Tests the TaskMetadata class"""

from typing import get_args

import pytest
from datasets import DatasetDict
from pydantic import ValidationError

import mteb
from mteb.abstasks import AbsTask
from mteb.abstasks.task_metadata import (
    _TASKTYPE2SIMPLIFIEDTASKTYPE,
    NoBibtexSpecified,
    TaskMetadata,
    TaskType,
)
from mteb.mocks import (
    MOCK_MAEB_TASK_GRID,
    MOCK_MIEB_TASK_GRID,
    MOCK_MULTIMODAL_TASKS,
    MOCK_MVEB_TASK_GRID,
    MOCK_TASK_TEST_GRID,
    MockBitextMiningTask,
    MockClassificationTask,
    MockClusteringTask,
    MockMultilingualClassificationTask,
    MockMultilingualParallelBitextMiningTask,
    MockMultilingualRetrievalTask,
    MockPairClassificationTask,
    MockRerankingTask,
    MockRetrievalTask,
    MockSTSTask,
)


def check_descriptive_stats(task):
    result_stat = task.calculate_descriptive_statistics()
    # remove descriptive task file
    task.metadata.descriptive_stat_path.unlink()
    task_stat = task.expected_stats

    for key, value in result_stat.items():
        assert key in task_stat
        assert value == task_stat[key]


@pytest.mark.parametrize("task", MOCK_TASK_TEST_GRID)
def test_descriptive_statistics_mock_tasks(task):
    check_descriptive_stats(task)


def test_descriptive_statistics_does_not_mutate_eval_splits():
    task = MockClassificationTask()
    eval_splits = list(task.metadata.eval_splits)

    for _ in range(2):
        task.calculate_descriptive_statistics(overwrite_results=True)
        task.metadata.descriptive_stat_path.unlink()

    assert task.metadata.eval_splits == eval_splits
    assert task.eval_splits == eval_splits


@pytest.mark.parametrize("task", MOCK_MIEB_TASK_GRID)
def test_descriptive_statistics_mock_mieb_tasks(task):
    pytest.importorskip("torchvision", reason="Image dependencies are not installed")
    check_descriptive_stats(task)


@pytest.mark.parametrize("task", MOCK_MAEB_TASK_GRID)
def test_descriptive_statistics_mock_maeb_tasks(task):
    pytest.importorskip("torchaudio", reason="Audio dependencies are not installed")
    check_descriptive_stats(task)


@pytest.mark.parametrize("task", MOCK_MVEB_TASK_GRID)
def test_descriptive_statistics_mock_mveb_tasks(task):
    pytest.importorskip(
        "torchcodec", reason="Video dependencies torchcodec are not installed"
    )
    check_descriptive_stats(task)


@pytest.mark.parametrize("task", MOCK_MULTIMODAL_TASKS)
def test_descriptive_statistics_mock_mmeb_tasks(task):
    pytest.importorskip(
        "torchcodec", reason="Video dependencies torchcodec are not installed"
    )
    check_descriptive_stats(task)


def test_all_task_types_have_a_simplified_task_type():
    """Every `TaskType` must have an entry in `_TASKTYPE2SIMPLIFIEDTASKTYPE`, otherwise
    `TaskMetadata.simplified_task_type` raises a `KeyError` for tasks of that type.
    """

    all_task_types = set(get_args(TaskType))
    mapped_task_types = set(_TASKTYPE2SIMPLIFIEDTASKTYPE.keys())

    missing = all_task_types - mapped_task_types
    assert not missing, (
        f"The following TaskType(s) are missing from _TASKTYPE2SIMPLIFIEDTASKTYPE: {sorted(missing)}"
    )

    extra = mapped_task_types - all_task_types
    assert not extra, (
        f"_TASKTYPE2SIMPLIFIEDTASKTYPE contains keys that aren't valid TaskType values: {sorted(extra)}"
    )


@pytest.fixture
def task_metadata(task_type: TaskType) -> TaskMetadata:
    return TaskMetadata(
        name="TestTask",
        description="Test task metadata",
        dataset={"path": "test/dataset", "revision": "test-revision"},
        type=task_type,
        eval_langs=["eng-Latn"],
        main_score="accuracy",
    )


@pytest.mark.parametrize("task_type", get_args(TaskType))
def test_every_task_type_has_a_hf_task_category(task_metadata: TaskMetadata):
    """`_hf_task_type` raises a `KeyError` for a `TaskType` without a Hugging Face task category,
    which stops the dataset card of every task of that type from being generated.
    """
    task_categories = task_metadata._hf_task_type()

    assert isinstance(task_categories, list)
    assert task_categories, f"{task_metadata.type} has no Hugging Face task category"
    assert all(isinstance(category, str) and category for category in task_categories)


def test_given_dataset_config_then_it_is_valid():
    my_task = TaskMetadata(
        name="MyTask",
        dataset={
            "path": "test/dataset",
            "revision": "1.0",
        },
        description="testing",
        reference=None,
        type="Classification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="map_at_1000",
        date=None,
        domains=None,
        license=None,
        task_subtypes=None,
        annotations_creators=None,
        dialect=None,
        sample_creation=None,
        bibtex_citation="",
    )
    assert my_task.dataset["path"] == "test/dataset"
    assert my_task.dataset["revision"] == "1.0"


def test_given_missing_dataset_path_then_it_throws():
    with pytest.raises(ValueError, match="dataset"):
        TaskMetadata(
            name="MyTask",
            description="testing",
            reference=None,
            type="Classification",
            category="t2t",
            modalities=["text"],
            eval_splits=["test"],
            eval_langs=["eng-Latn"],
            main_score="map_at_1000",
            date=None,
            domains=None,
            license=None,
            task_subtypes=None,
            annotations_creators=None,
            dialect=None,
            sample_creation=None,
            bibtex_citation="",
        )


def test_given_missing_revision_path_then_it_throws():
    with pytest.raises(ValueError, match="dataset.revision"):
        TaskMetadata(
            name="MyTask",
            dataset={
                "path": "test/dataset",
            },
            description="testing",
            reference=None,
            type="Classification",
            category="t2t",
            modalities=["text"],
            eval_splits=["test"],
            eval_langs=["eng-Latn"],
            main_score="map_at_1000",
            date=None,
            domains=None,
            license=None,
            task_subtypes=None,
            annotations_creators=None,
            dialect=None,
            sample_creation=None,
            bibtex_citation="",
        )


def test_given_none_revision_path_then_it_logs_warning(
    caplog: pytest.LogCaptureFixture,
):
    with pytest.raises(ValidationError):
        TaskMetadata(
            name="MyTask",
            dataset={"path": "test/dataset", "revision": None},
            description="testing",
            reference=None,
            type="Classification",
            category="t2t",
            modalities=["text"],
            eval_splits=["test"],
            eval_langs=["eng-Latn"],
            main_score="map_at_1000",
            date=None,
            domains=None,
            license=None,
            task_subtypes=None,
            annotations_creators=None,
            dialect=None,
            sample_creation=None,
            bibtex_citation="",
        )


def test_unfilled_metadata_is_not_filled():
    assert (
        TaskMetadata(
            name="MyTask",
            dataset={
                "path": "test/dataset",
                "revision": "1.0",
            },
            description="testing",
            reference=None,
            type="Classification",
            category="t2t",
            modalities=["text"],
            eval_splits=["test"],
            eval_langs=["eng-Latn"],
            main_score="map_at_1000",
            date=None,
            domains=None,
            license=None,
            task_subtypes=None,
            annotations_creators=None,
            dialect=None,
            sample_creation=None,
            bibtex_citation="",
        ).is_filled()
        is False
    )


def test_filled_metadata_is_filled():
    assert (
        TaskMetadata(
            name="MyTask",
            dataset={
                "path": "test/dataset",
                "revision": "1.0",
            },
            description="testing",
            reference="https://aclanthology.org/W19-6138/",
            type="Classification",
            category="t2t",
            modalities=["text"],
            eval_splits=["test"],
            eval_langs=["eng-Latn"],
            main_score="map_at_1000",
            date=("2021-01-01", "2021-12-31"),
            domains=["Non-fiction", "Written"],
            license="mit",
            task_subtypes=["Thematic clustering"],
            annotations_creators="expert-annotated",
            dialect=[],
            sample_creation="found",
            bibtex_citation="Someone et al",
        ).is_filled()
        is True
    )


def test_contributed_by_field():
    my_task = TaskMetadata(
        name="MyTask",
        dataset={"path": "test/dataset", "revision": "1.0"},
        description="A test dataset.",
        reference=None,
        type="Classification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="map_at_1000",
        date=None,
        domains=None,
        license=None,
        task_subtypes=None,
        annotations_creators=None,
        dialect=None,
        sample_creation=None,
        bibtex_citation="",
        contributed_by="Acme Corp",
    )
    assert my_task.contributed_by == "Acme Corp"


@pytest.mark.parametrize(
    ("date", "is_valid"),
    [
        (("2022-01-01", "2023-06-30"), True),
        (("2022-12-22", "2022-12-22"), True),
        (None, True),
        (("2024-08-28", "2022-03-28"), False),
    ],
)
def test_validate_metadata_date_range(date, is_valid):
    my_task = TaskMetadata(
        name="MyTask",
        dataset={"path": "test/dataset", "revision": "1.0"},
        description="testing",
        type="Classification",
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=date,
    )
    if is_valid:
        my_task._validate_metadata()
    else:
        with pytest.raises(ValueError, match="start date is after the end date"):
            my_task._validate_metadata()


@pytest.mark.parametrize(
    ("bibtex_citation", "expected_title"),
    [
        pytest.param(
            "@inproceedings{doe2024,\n"
            "  author = {Doe, Jane},\n"
            "  booktitle = {Proceedings of the Conference},\n"
            "  title = {A Paper Title},\n"
            "}",
            "A Paper Title",
            id="booktitle-before-title",
        ),
        pytest.param(
            "@inproceedings{agirre2012,\n"
            "  title = {{S}em{E}val-2012 Task 6: A Pilot on Semantic Textual Similarity},\n"
            "  booktitle = {Proceedings of {S}em{E}val 2012},\n"
            "}",
            "SemEval-2012 Task 6: A Pilot on Semantic Textual Similarity",
            id="nested-braces",
        ),
        pytest.param(
            "@article{doe2024,\n  title = {A Title Split\n    over Two Lines},\n}",
            "A Title Split over Two Lines",
            id="multi-line-title",
        ),
        pytest.param(
            "@article{doe2024,\n  Title = {A Capitalized Field Name},\n}",
            "A Capitalized Field Name",
            id="capitalized-field-name",
        ),
        pytest.param(
            "@misc{doe2024,\n  booktitle = {Proceedings of the Conference},\n}",
            None,
            id="no-title",
        ),
    ],
)
def test_extract_bibtex_title(bibtex_citation, expected_title):
    assert TaskMetadata._extract_bibtex_title(bibtex_citation) == expected_title


@pytest.mark.parametrize("include_cite", [True, False])
@pytest.mark.parametrize(
    "bibtex_citation",
    [
        NoBibtexSpecified,
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
        pytest.param(" ", id="single-space"),
        pytest.param("\n        ", id="newline-and-indent"),
    ],
)
def test_intext_citation_without_citation_is_empty(bibtex_citation, include_cite):
    metadata = MockClassificationTask().metadata.model_copy(
        update={"bibtex_citation": bibtex_citation}
    )
    assert not metadata.intext_citation(include_cite=include_cite)


def test_intext_citation_with_citation():
    metadata = MockClassificationTask().metadata.model_copy(
        update={"bibtex_citation": "@article{doe2024,\n  title = {A Paper Title},\n}"}
    )
    assert metadata.intext_citation() == "\\cite{doe2024}"
    assert metadata.intext_citation(include_cite=False) == "doe2024"


def test_task_hf_config():
    task = mteb.get_task("ArguAna")
    config = task._create_task_hf_config()
    assert config.name == task.metadata.name
    assert config.description == task.metadata.description
    assert config.evaluation_framework == "mteb"
    assert len(config.tasks) == 2

    assert config.tasks[0].id == "ArguAna"
    assert config.tasks[0].config is None

    assert config.tasks[1].id == "ArguAna_default_test"
    assert config.tasks[1].config == "default"
    assert config.tasks[1].split == "test"

    assert (
        config.to_yaml()
        == """name: ArguAna
description: 'ArguAna: Retrieval of the Best Counterargument without Prior Topic Knowledge'
evaluation_framework: mteb
tasks:
- id: ArguAna
- id: ArguAna_default_test
  config: default
  split: test
"""
    )


def test_task_hf_config_from_existing():
    task1 = mteb.get_task("MIRACLRetrievalHardNegatives")
    task2 = mteb.get_task("MIRACLRetrievalHardNegatives.v2")

    config1 = task1._create_task_hf_config()
    config2 = task2._create_task_hf_config(config1)

    assert len(config2.tasks) == 2 * len(config1.tasks)

    assert any(t.id == "MIRACLRetrievalHardNegatives" for t in config2.tasks)
    assert any(t.id == "MIRACLRetrievalHardNegatives.v2" for t in config2.tasks)


@pytest.mark.parametrize(
    "task_cls",
    [
        MockBitextMiningTask,
        MockClassificationTask,
        MockClusteringTask,
        MockMultilingualClassificationTask,
        MockMultilingualParallelBitextMiningTask,
        MockMultilingualRetrievalTask,
        MockPairClassificationTask,
        MockRerankingTask,
        MockRetrievalTask,
        MockSTSTask,
    ],
)
def test_push_dataset_to_hub_forwards_kwargs(
    task_cls: type[AbsTask], monkeypatch: pytest.MonkeyPatch
):
    """Every config of a dataset pushed with `private=True` has to be private."""
    private = []
    monkeypatch.setattr(
        DatasetDict,
        "push_to_hub",
        lambda self, *args, **kwargs: private.append(kwargs.get("private")),
    )
    monkeypatch.setattr(
        TaskMetadata, "push_dataset_card_to_hub", lambda self, repo_name: None
    )

    task_cls().push_dataset_to_hub("org/dataset", private=True)

    assert private
    assert all(private)
