import subprocess
import sys

import pytest

import mteb
from mteb import get_task, get_tasks
from mteb.abstasks.abstask import AbsTask
from mteb.abstasks.aggregate_task_metadata import AggregateTaskMetadata
from mteb.abstasks.task_metadata import TaskType
from mteb.filter_tasks import filter_tasks
from mteb.get_tasks import _TASK_RENAMES, _TASKS_REGISTRY, MTEBTasks
from mteb.mocks.mock_tasks import MockAggregatedTask, MockRetrievalTask
from mteb.types import Modalities

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    "task_name", ["BornholmBitextMining", "CQADupstackRetrieval", "Birdsnap"]
)
@pytest.mark.parametrize("eval_splits", [["test"], None])
def test_get_task(
    task_name: str,
    eval_splits: list[str] | None,
):
    task = get_task(
        task_name,
        eval_splits=eval_splits,
    )
    assert isinstance(task, AbsTask)
    assert task.metadata.name == task_name
    if eval_splits:
        for split in task.eval_splits:
            assert split in eval_splits
    else:
        assert task.eval_splits == task.metadata.eval_splits


def test_get_task_eval_splits_keeps_only_task_splits():
    """Splits that are not evaluation splits of the task are dropped, instead of being evaluated
    and failing with a KeyError when the split is looked up in the dataset.
    """
    task = get_task(
        "PoemSentimentClassification.v2", eval_splits=["validation", "train"]
    )
    assert task.eval_splits == ["validation"]

    with pytest.raises(ValueError, match="evaluation splits"):
        get_task("NFCorpus", eval_splits=["dev"])


def test_get_tasks_empty_selection():
    assert len(get_tasks(tasks=[])) == 0
    assert len(get_tasks(tasks=None)) > 0


def test_get_tasks_eval_splits_skips_tasks_without_the_split():
    """Tasks without any of the requested splits are skipped, like tasks without the requested languages."""
    tasks = get_tasks(languages=["eng"], task_types=["Retrieval"], eval_splits=["dev"])

    names = {t.metadata.name for t in tasks}
    assert "MSMARCO" in names
    assert "NFCorpus" not in names
    for task in tasks:
        assert task.eval_splits == ["dev"]

    with_tasks = get_tasks(tasks=["MSMARCO", "NFCorpus"], eval_splits=["dev"])
    assert [t.metadata.name for t in with_tasks] == ["MSMARCO"]


@pytest.mark.parametrize(("old_name", "new_name"), list(_TASK_RENAMES.items()))
def test_get_task_with_renamed_task_name(old_name: str, new_name: str) -> None:
    """An old task name warns and returns the task under its new name."""
    with pytest.warns(UserWarning, match="has been renamed"):
        task = get_task(old_name)
    assert task.metadata.name == new_name

    with pytest.warns(UserWarning, match="has been renamed"):
        tasks = get_tasks(tasks=[old_name])
    assert [t.metadata.name for t in tasks] == [new_name]


def test_get_tasks_filtering():
    """Tests that get_tasks filters tasks for languages within the task, i.e. that a multilingual task returns only relevant subtasks for the
    specified languages
    """
    tasks = get_tasks(languages=["eng"])

    for task in tasks:
        if (
            task.metadata.is_multilingual
            and task.metadata.name != "STS17MultilingualVisualSTSEng"
        ):
            assert isinstance(task.metadata.eval_langs, dict)

            for hf_subset in task.hf_subsets:
                assert "eng-Latn" in task.metadata.eval_langs[hf_subset], (
                    f"{task.metadata.name}"
                )


@pytest.mark.parametrize(
    "name",
    [
        "tasks",
        "languages",
        "script",
        "domains",
        "task_types",
        "categories",
        "modalities",
        "eval_splits",
    ],
)
def test_get_tasks_rejects_single_string(name: str):
    """A single string would be read as a sequence of characters."""
    with pytest.raises(TypeError, match=f"`{name}` must be a list of strings"):
        get_tasks(**{name: "eng"})


@pytest.mark.parametrize("name", ["languages", "script", "eval_splits", "hf_subsets"])
def test_get_task_rejects_single_string(name: str):
    with pytest.raises(TypeError, match=f"`{name}` must be a list of strings"):
        get_task("MassiveIntentClassification", **{name: "nb"})


@pytest.mark.parametrize(
    ("method", "name"),
    [
        ("filter_eval_splits", "eval_splits"),
        ("filter_languages", "languages"),
        ("filter_languages", "script"),
        ("filter_languages", "hf_subsets"),
    ],
)
def test_task_filter_methods_reject_single_string(method: str, name: str):
    task = get_task("MassiveIntentClassification")
    kwargs: dict[str, object] = {name: "nb"}
    if method == "filter_languages":
        kwargs.setdefault("languages", None)

    with pytest.raises(TypeError, match=f"`{name}` must be a list of strings"):
        getattr(task, method)(**kwargs)


@pytest.mark.parametrize("method", ["to_dataframe", "to_markdown", "to_latex"])
def test_task_table_methods_reject_single_string(method: str):
    """A single string would be read as a sequence of characters."""
    with pytest.raises(TypeError, match="`properties` must be a list of strings"):
        getattr(get_tasks(tasks=["STS12"]), method)(properties="name")


@pytest.mark.parametrize("script", [["Cyrl"], None])
@pytest.mark.parametrize("task_types", [["Classification"], ["Clustering"], None])
@pytest.mark.parametrize("modalities", [["text"], ["image"], None])
def test_mteb_mteb_tasks(
    script: list[str],
    task_types: list[TaskType] | None,
    modalities: list[Modalities] | None,
):
    tasks = mteb.get_tasks(script=script, task_types=task_types, modalities=modalities)
    assert isinstance(tasks, MTEBTasks)
    langs = tasks.languages
    for t in tasks:
        assert len(langs.intersection(t.languages)) > 0

    # check for header of a table
    n_langs = len(tasks)
    assert len(tasks.to_markdown().split("\n")) - 3 == n_langs


def test_task_markdown_keeps_multiline_metadata_in_one_cell():
    tasks = mteb.get_tasks(tasks=["STS12"])
    tasks[0].metadata = tasks[0].metadata.model_copy(
        update={"description": "a | b\r\nsecond line\nlast line"}
    )

    rows = tasks.to_markdown(properties=["description"]).splitlines()

    assert len(rows) == 3
    assert r"a \| b<br>second line<br>last line" in rows[2]


def test_empty_tasks_to_dataframe_preserves_columns():
    properties = ["name", "type", "domains"]
    df = mteb.get_tasks(tasks=[]).to_dataframe(properties)

    assert df.empty
    assert df.columns.tolist() == properties


@pytest.mark.parametrize("include_citation_in_name", [True, False])
def test_empty_tasks_to_latex(include_citation_in_name: bool):
    tasks = mteb.get_tasks(tasks=[])

    latex = tasks.to_latex(include_citation_in_name=include_citation_in_name)

    assert "\\begin{tabular}" in latex


@pytest.mark.parametrize("include_citation_in_name", [True, False])
def test_mteb_tasks_to_latex(include_citation_in_name: bool):
    tasks = mteb.get_tasks(tasks=["STS12", "Banking77Classification"])

    latex = tasks.to_latex(include_citation_in_name=include_citation_in_name)

    assert "\\begin{tabular}" in latex
    for task in tasks:
        assert task.metadata.name in latex
        # the in-text citation is added to the name of the task
        assert (task.metadata.intext_citation() in latex) is include_citation_in_name


def test_mteb_tasks_to_latex_escapes_metadata_but_keeps_citations():
    tasks = mteb.get_tasks(tasks=["STS12"])
    tasks[0].metadata = tasks[0].metadata.model_copy(
        update={"name": "task_1", "description": "Q&A at 50% #1"}
    )

    latex = tasks.to_latex(properties=["type", "name", "description", "eval_splits"])

    assert r"eval\_splits" in latex
    assert r"task\_1 " + tasks[0].metadata.intext_citation() in latex
    assert r"Q\&A at 50\% \#1" in latex


def test_mteb_tasks_to_dataframe_uses_filtered_task():
    tasks = mteb.get_tasks(
        tasks=["MassiveIntentClassification"], languages=["dan"], eval_splits=["test"]
    )

    df = tasks.to_dataframe(["languages", "bcp47_codes", "eval_splits", "hf_subsets"])

    assert df.iloc[0].to_dict() == {
        "languages": ["dan"],
        "bcp47_codes": ["dan-Latn"],
        "eval_splits": ["test"],
        "hf_subsets": ["da"],
    }


def test_mteb_tasks_to_latex_mixed_none_and_list_cells():
    tasks = mteb.get_tasks(tasks=["CQADupstackRetrieval-Fa", "STS12"])

    # First row is a list, second row is None
    latex = tasks.to_latex(
        properties=("name", "type", "adapted_from"),
        include_citation_in_name=False,
    )
    assert "CQADupstackRetrieval-Fa" in latex
    assert "STS12" in latex

    # First row is None, second row is a list with more entries than limit_n_entries
    reversed_tasks = mteb.get_tasks(tasks=["STS12", "CQADupstackRetrieval-Fa"])
    reversed_tasks[1].metadata = reversed_tasks[1].metadata.model_copy(
        update={"adapted_from": ["TaskA", "TaskB", "TaskC", "TaskD"]}
    )
    latex_reversed = reversed_tasks.to_latex(
        properties=("name", "type", "adapted_from"),
        include_citation_in_name=False,
        limit_n_entries=2,
    )
    assert "['TaskA', 'TaskB', ...]" in latex_reversed
    assert "TaskC" not in latex_reversed


def test_mteb_tasks_tables_keep_set_brackets_when_limiting_entries():
    # `scripts` is a set, and MassiveIntentClassification has more than three of them
    tasks = mteb.get_tasks(tasks=["MassiveIntentClassification"])

    markdown = tasks.to_markdown(properties=["scripts"])
    latex = tasks.to_latex(
        properties=["type", "name", "scripts"], include_citation_in_name=False
    )

    assert "{'Arab', 'Armn', 'Beng', ...}" in markdown
    assert "\\{'Arab', 'Armn', 'Beng', ...\\}" in latex


@pytest.mark.parametrize("group_indices", ["name", ["type", "name"], None])
def test_mteb_tasks_to_latex_group_indices(group_indices: str | list[str] | None):
    tasks = mteb.get_tasks(tasks=["STS12", "Banking77Classification"])

    latex = tasks.to_latex(group_indices=group_indices, include_citation_in_name=False)

    for task in tasks:
        assert task.metadata.name in latex


@pytest.mark.parametrize("modalities", [["text"], ["image"], ["text", "image"]])
def test_get_tasks_with_exclusive_modality_filter(modalities):
    """Test exclusive_modality_filter with actual tasks (if available)"""
    text_tasks_exclusive = get_tasks(
        modalities=modalities, exclusive_modality_filter=True
    )
    for task in text_tasks_exclusive:
        assert set(task.modalities) == set(modalities)


def test_get_tasks_privacy_filtering():
    """Test that get_tasks correctly filters by privacy status"""
    # By default, should only return public datasets (exclude_private=True)
    public_tasks = get_tasks()

    # Should include private datasets when explicitly requested
    all_tasks = get_tasks(exclude_private=False)

    # All tasks should contain at least as many or more tasks than public tasks
    assert len(all_tasks) >= len(public_tasks)

    # All returned tasks should be public when exclude_private=True
    for task in public_tasks:
        assert (
            task.metadata.is_public is not False
        )  # None or True are both considered public


def test_import_does_not_warn_about_beta_tasks():
    result = subprocess.run(
        [sys.executable, "-c", "import mteb"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "is currently in beta" not in result.stderr


def test_beta_subtask_makes_aggregate_beta(monkeypatch):

    class BetaTask(MockRetrievalTask):
        metadata = MockRetrievalTask.metadata.model_copy(update={"is_beta": True})

    class Aggregate(MockAggregatedTask):
        metadata = AggregateTaskMetadata(
            name="TestBetaAggregate",
            description="An aggregate with one beta task.",
            type="Retrieval",
            main_score="ndcg_at_10",
            eval_splits=["test"],
            tasks=[MockRetrievalTask(), BetaTask()],
        )

    monkeypatch.setitem(_TASKS_REGISTRY, Aggregate.metadata.name, Aggregate)
    with pytest.warns(UserWarning, match="TestBetaAggregate.*is currently in beta"):
        task = get_task(Aggregate.metadata.name)
    assert not filter_tasks([task], exclude_beta=True, exclude_aggregate=False)


def test_get_tasks_warning_with_beta_tasks():
    """Test that get_tasks gives a warning when beta tasks are included"""
    with pytest.warns(UserWarning, match="is currently in beta"):
        get_tasks(exclude_beta=False)


@pytest.mark.parametrize("language", ["zho-Hant", "srp-Latn"])
def test_get_tasks_language_with_script_filter_regression_5720(language: str):
    """Raised in https://github.com/embeddings-benchmark/mteb/pull/5720/"""
    tasks = get_tasks(languages=[language])

    assert tasks
    for task in tasks:
        assert language in task.bcp47_codes, (
            f"Task {task.metadata.name} does not contain the correct language script"
        )


def test_get_tasks_language_and_separate_script_filter_regression_5720():
    """Raised in https://github.com/embeddings-benchmark/mteb/pull/5720/ (control: a bare language with a separate script)"""
    tasks = get_tasks(languages=["zho"], script=["Hant"])

    assert tasks
    for task in tasks:
        assert "zho-Hant" in task.bcp47_codes


@pytest.mark.parametrize(
    ("languages", "script"),
    [(["srp-Latn"], ["Latn"]), (["srp-Latn"], ["Cyrl"])],
)
def test_language_script_code_with_script_filter_raises_regression_5720(
    languages, script
):
    """Raised in https://github.com/embeddings-benchmark/mteb/pull/5720/"""
    with pytest.raises(ValueError, match="script"):
        get_tasks(languages=languages, script=script)
    with pytest.raises(ValueError, match="script"):
        get_tasks(tasks=["FloresBitextMining"], languages=languages, script=script)
    with pytest.raises(ValueError, match="script"):
        filter_tasks(get_tasks(), languages=languages, script=script)
    with pytest.raises(ValueError, match="script"):
        get_task("FloresBitextMining").filter_languages(languages, script)


def test_get_tasks_language_and_script_regression_5768():
    """Raised in https://github.com/embeddings-benchmark/mteb/issues/5768

    Without `tasks=`, a language and script filter raised if a task had the language in one
    subset and the script in another (e.g. MultiEURLEX has `eng-Latn` and `bul-Cyrl`, but no
    English or Russian in Cyrillic). Such a task should be skipped, as it is with `tasks=`.
    """
    kwargs = dict(languages=["eng", "rus"], script=["Cyrl"])

    tasks = get_tasks(**kwargs)

    assert tasks
    for task in tasks:
        assert {"eng-Cyrl", "rus-Cyrl"} & set(task.bcp47_codes)

    names = {t.metadata.name for t in tasks}
    assert "GeoreviewClassification.v2" in names
    assert "MultiEURLEXMultilabelClassification.v2" not in names
    with_tasks = get_tasks(
        tasks=["GeoreviewClassification.v2", "MultiEURLEXMultilabelClassification.v2"],
        **kwargs,
    )
    assert [t.metadata.name for t in with_tasks] == ["GeoreviewClassification.v2"]


def test_get_tasks_exclusive_language_filter():
    """Test that exclusive_language_filter removes subsets that contain other languages"""
    [sts22] = get_tasks(tasks=["STS22.v2"], languages=["eng"])
    assert sts22.hf_subsets == ["en", "de-en", "es-en", "pl-en", "zh-en"]

    [sts22] = get_tasks(
        tasks=["STS22.v2"], languages=["eng"], exclusive_language_filter=True
    )
    assert sts22.hf_subsets == ["en"]


def test_get_tasks_exclusive_language_filter_without_tasks_regression_5768():
    """Raised in https://github.com/embeddings-benchmark/mteb/issues/5768

    `exclusive_language_filter` was only applied with `tasks=`, so without it cross-lingual
    subsets such as `de-en` were kept for an English-only filter.
    """
    tasks = get_tasks(
        languages=["eng"], task_types=["STS"], exclusive_language_filter=True
    )

    sts22 = next(t for t in tasks if t.metadata.name == "STS22.v2")
    assert sts22.hf_subsets == ["en"]


def test_get_tasks_exclusive_language_filter_without_languages_warns():
    """Raised in https://github.com/embeddings-benchmark/mteb/pull/5826

    `exclusive_language_filter` needs `languages`; without them it is ignored with a warning
    instead of removing every task.
    """
    with pytest.warns(UserWarning, match="exclusive_language_filter"):
        tasks = get_tasks(exclusive_language_filter=True)

    assert tasks
    assert [t.metadata.name for t in tasks] == [t.metadata.name for t in get_tasks()]


@pytest.mark.parametrize(
    "filters",
    [{"languages": ["eng"]}, {"script": ["Latn"]}, {"eval_splits": ["test"]}],
)
def test_get_tasks_reads_iterators_once(filters: dict[str, list[str]]):
    """A generator was used up by the first task, so the others saw an empty filter."""

    def describe(tasks):
        return [(t.metadata.name, t.hf_subsets, t.eval_splits) for t in tasks]

    iterators = {name: (value for value in values) for name, values in filters.items()}

    assert describe(mteb.get_tasks(**iterators)) == describe(mteb.get_tasks(**filters))
