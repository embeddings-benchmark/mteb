"""Tests for `mteb.data_cleaning`."""

import re
from collections.abc import Callable

import pytest
from datasets import Dataset, DatasetDict

import mteb
from mteb.abstasks.abstask import AbsTask
from mteb.data_cleaning import (
    remove_by_audio_duration,
    remove_by_image_size,
    remove_by_text_length,
    remove_by_video_duration,
    remove_conflicting_labels,
    remove_duplicates,
    remove_train_leakage,
    remove_unlabeled,
    sample_retrieval_queries,
)
from mteb.data_cleaning._duplicates import _keep_first_occurrence
from mteb.data_cleaning._filtering import _derived_task_name, _row_key
from mteb.mocks import (
    MockAny2AnyRetrievalI2TTask,
    MockAny2AnyRetrievalT2ITask,
    MockAudioClassification,
    MockAudioClusteringTask,
    MockClassificationTask,
    MockClusteringTask,
    MockImageClassificationTask,
    MockImageTextPairClassificationTask,
    MockMultilabelClassification,
    MockMultilingualClassificationTask,
    MockPairClassificationTask,
    MockRegressionTask,
    MockRerankingTask,
    MockRetrievalTask,
    MockSTSTask,
    MockVideoClassification,
    MockVideoClusteringTask,
    MockVisualSTSTask,
)
from mteb.mocks.mock_tasks.reranking import MockAggregatedTask
from mteb.results import TaskResult


def _alphanumeric(text: str) -> str:
    """An example of a looser comparison: ignore case, punctuation and repeated whitespace."""
    return " ".join(re.sub(r"[^\w\s]", "", text.casefold()).split())


def _load_or_skip(task: AbsTask) -> None:
    """Load a task's data, skipping the test if this environment cannot represent its modality.

    The mocks build their audio and video columns with `cast_column`, which encodes the data and needs optional
    dependencies that the lowest-dependency CI run does not install. Skipping on the failure itself, rather than
    on the presence of a particular package, keeps the test running wherever the data can actually be built.
    """
    try:
        task.load_data()
    except ImportError as error:
        pytest.skip(f"modality dependencies are not installed: {error}")


def _classification_task() -> MockClassificationTask:
    task = MockClassificationTask()
    task.dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"text": ["a shared text", "train only"], "label": [0, 1]}
            ),
            "test": Dataset.from_dict(
                {
                    "text": ["a shared text", "a shared text ", "hi", "long text"],
                    "label": [0, 1, 0, 0],
                }
            ),
        }
    )
    task.data_loaded = True
    return task


def test_keep_first_occurrence_returns_the_first_of_each_distinct_row() -> None:
    assert _keep_first_occurrence([("a",), ("a",), ("b",), ("a",)]) == [0, 2]


def test_row_key_distinguishes_differently_split_rows() -> None:
    assert _row_key(("a", "b")) != _row_key(("ab", ""))


def test_remove_duplicates_keeps_first_occurrence_per_split() -> None:
    task = _classification_task()

    cleaned = remove_duplicates(task)

    # "a shared text " is a duplicate of "a shared text" once stripped
    assert cleaned.dataset["test"]["text"] == ["a shared text", "hi", "long text"]
    # duplicates are removed within a split, so the train occurrence is untouched
    assert cleaned.dataset["train"]["text"] == ["a shared text", "train only"]


def test_remove_duplicates_keeps_the_other_columns_aligned() -> None:
    task = _classification_task()

    cleaned = remove_duplicates(task)

    assert cleaned.dataset["test"]["label"] == [0, 0, 0]


def test_remove_duplicates_returns_a_copy_and_leaves_the_original_alone() -> None:
    task = _classification_task()
    before = list(task.dataset["test"]["text"])

    cleaned = remove_duplicates(task)

    assert cleaned is not task
    assert task.dataset["test"]["text"] == before
    assert len(cleaned.dataset["test"]) < len(task.dataset["test"])


def test_remove_duplicates_can_be_restricted_to_a_split() -> None:
    task = _classification_task()

    cleaned = remove_duplicates(task, splits=["train"])

    assert len(cleaned.dataset["test"]) == 4


def test_remove_duplicates_loads_the_data_onto_the_copy_only() -> None:
    task = MockClassificationTask()
    assert not task.data_loaded

    cleaned = remove_duplicates(task)

    assert cleaned.data_loaded
    # loading is part of filtering, so it must not reach the task that was passed in
    assert not task.data_loaded
    assert task.dataset is None


@pytest.mark.parametrize(
    ("normalization", "expected"),
    [
        (str.strip, ["Wake me up!", "wake me up", "wake me up!", "wake  me  up"]),
        (
            lambda text: text.strip().casefold(),
            ["Wake me up!", "wake me up", "wake  me  up"],
        ),
        (_alphanumeric, ["Wake me up!"]),
    ],
)
def test_remove_duplicates_compares_text_as_normalization_rewrites_it(
    normalization: Callable[[str], str], expected: list[str]
) -> None:
    task = MockClassificationTask()
    texts = ["Wake me up!", "wake me up", "wake me up!", "wake  me  up"]
    task.dataset = DatasetDict(
        {"test": Dataset.from_dict({"text": texts, "label": [0] * len(texts)})}
    )
    task.data_loaded = True

    cleaned = remove_duplicates(task, normalization=normalization)

    assert cleaned.dataset["test"]["text"] == expected


def _multilingual_task() -> MockMultilingualClassificationTask:
    task = MockMultilingualClassificationTask()
    # the mock shares one DatasetDict between its subsets, so give each subset its own
    task.dataset = {
        subset: DatasetDict(
            {
                "test": Dataset.from_dict(
                    {"text": ["duplicated", "duplicated"], "label": [0, 1]}
                )
            }
        )
        for subset in ("eng", "fra")
    }
    task.data_loaded = True
    return task


def test_remove_duplicates_applies_to_every_subset() -> None:
    task = _multilingual_task()

    cleaned = remove_duplicates(task)

    for subset in cleaned.dataset:
        assert cleaned.dataset[subset]["test"]["text"] == ["duplicated"]


def test_remove_duplicates_can_be_restricted_to_a_subset() -> None:
    task = _multilingual_task()

    cleaned = remove_duplicates(task, subsets=["eng"])

    assert cleaned.dataset["eng"]["test"]["text"] == ["duplicated"]
    assert cleaned.dataset["fra"]["test"]["text"] == ["duplicated", "duplicated"]


def test_remove_duplicates_uses_both_columns_of_a_pair_task() -> None:
    task = MockPairClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["same", "same", "same"],
                    "sentence2": ["other", "different", "other"],
                    "labels": [1, 0, 1],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_duplicates(task)

    # only the third row duplicates the first, the second differs in `sentence2`
    assert cleaned.dataset["test"]["sentence2"] == ["other", "different"]


def test_remove_duplicates_applies_within_a_row_of_a_clustering_task() -> None:
    task = MockClusteringTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentences": [["repeated", "repeated", "distinct"]],
                    "labels": [[0, 1, 2]],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_duplicates(task)

    row = cleaned.dataset["test"][0]
    assert row["sentences"] == ["repeated", "distinct"]
    # the labels of a cluster are filtered alongside its sentences
    assert row["labels"] == [0, 2]


@pytest.mark.parametrize(
    ("task_class", "column"),
    [
        (MockImageClassificationTask, "image"),
        (MockAudioClassification, "audio"),
        (MockVideoClassification, "video"),
    ],
)
def test_remove_duplicates_compares_non_text_by_content(
    task_class: type[AbsTask], column: str
) -> None:
    task = task_class()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    # row 0 repeated, so only a hash of the content can tell it apart from row 1
    task.dataset[split] = task.dataset[split].select([0, 0, 1])

    cleaned = remove_duplicates(task)

    assert len(cleaned.dataset[split]) == 2


def test_remove_duplicates_raises_for_unknown_columns() -> None:
    task = _classification_task()

    with pytest.raises(KeyError, match="not_a_column"):
        remove_duplicates(task, columns=["not_a_column"])


def test_remove_duplicates_raises_when_nothing_is_selected() -> None:
    task = _classification_task()

    with pytest.raises(ValueError, match="do not select any data"):
        remove_duplicates(task, splits=["nope"])


def test_remove_duplicates_renames_the_cleaned_task() -> None:
    task = _classification_task()

    cleaned = remove_duplicates(task)

    assert cleaned.metadata.name == "MockClassificationTask (remove_duplicates)"
    assert cleaned.metadata.adapted_from == ["MockClassificationTask"]
    # the published task, and every other instance of it, keeps its own name
    assert task.metadata.name == "MockClassificationTask"
    assert MockClassificationTask.metadata.name == "MockClassificationTask"


def test_remove_duplicates_does_not_rename_when_it_removes_nothing() -> None:
    cleaned = remove_duplicates(_classification_task(), splits=["train"])

    assert cleaned.metadata.name == "MockClassificationTask"


def test_remove_duplicates_does_not_repeat_itself_in_the_name() -> None:
    cleaned = remove_duplicates(remove_duplicates(_classification_task()))

    assert cleaned.metadata.name == "MockClassificationTask (remove_duplicates)"


def test_remove_duplicates_restores_the_published_name_on_unload() -> None:
    cleaned = remove_duplicates(_classification_task())

    cleaned.unload_data()

    assert cleaned.metadata.name == "MockClassificationTask"


def test_remove_duplicates_returns_a_task_that_can_be_evaluated() -> None:
    task = MockSTSTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["a", "a", "b"],
                    "sentence2": ["x", "x", "y"],
                    "score": [1.0, 1.0, 2.0],
                }
            )
        }
    )
    task.data_loaded = True
    cleaned = remove_duplicates(task)
    model = mteb.get_model("mteb/baseline-random-encoder")

    results = mteb.evaluate(model, [cleaned], cache=None, co2_tracker=False)

    assert results[0].task_name == "MockSTSTask (remove_duplicates)"


def test_remove_duplicates_result_records_the_cleaned_task_name() -> None:
    cleaned = remove_duplicates(_classification_task())
    scores = {"test": {"default": {"accuracy": 1.0, "main_score": 1.0}}}

    result = TaskResult.from_task_results(cleaned, scores, evaluation_time=1.0)

    assert result.task_name == "MockClassificationTask (remove_duplicates)"


def _retrieval_split(task: MockRetrievalTask) -> tuple[str, str]:
    subset = next(iter(task.dataset))
    return subset, next(iter(task.dataset[subset]))


def test_sample_retrieval_queries_keeps_corpus_and_matching_judgements() -> None:
    task = MockRetrievalTask()
    sampled = sample_retrieval_queries(task, max_queries=1, seed=7)
    assert not task.data_loaded
    assert sampled.metadata.name != task.metadata.name

    task.load_data()
    again = sample_retrieval_queries(task, max_queries=1, seed=7)
    for split, original in task.dataset["default"].items():
        data = sampled.dataset["default"][split]
        assert len(original["queries"]) == 2
        (qid,) = data["queries"]["id"]
        assert again.dataset["default"][split]["queries"]["id"] == [qid]
        assert data["corpus"]["id"] == original["corpus"]["id"]
        assert data["relevant_docs"] == {qid: original["relevant_docs"][qid]}
        assert data["top_ranked"] is None


def test_sampled_corpus_keeps_judged_documents_and_reranking_candidates() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    original = task.dataset[subset][split]
    ids = ["d3", "d1", "d4", "d2", "d5", "d6"]
    original["corpus"] = Dataset.from_dict({"id": ids, "text": ids})
    original["relevant_docs"] = {"q1": {"d1": 2, "d2": 0}, "q2": {"d6": 1}}
    original["top_ranked"] = {"q1": ["d4", "d3"], "q2": []}

    sampled = sample_retrieval_queries(task, max_queries=1, max_documents=4)
    data = sampled.dataset[subset][split]
    assert data["corpus"]["id"] == ["d3", "d1", "d4", "d2"]
    assert data["queries"]["id"] == ["q1"]
    assert data["relevant_docs"] == {"q1": {"d1": 2, "d2": 0}}
    assert data["top_ranked"] == {"q1": ["d4", "d3"]}
    assert original["corpus"]["id"] == ids
    assert (
        sampled.metadata.name
        != sample_retrieval_queries(task, max_queries=1).metadata.name
    )

    with pytest.raises(ValueError, match="max_documents"):
        sample_retrieval_queries(task, max_queries=1, max_documents=3)

    original["top_ranked"]["q1"].append("missing")
    with pytest.raises(ValueError, match="missing from the corpus"):
        sample_retrieval_queries(task, max_queries=1, max_documents=5)


def test_sample_retrieval_queries_caps_documents_even_when_all_queries_fit() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    ids = ["d1", "d2", "d3", "d4", "d5"]
    task.dataset[subset][split]["corpus"] = Dataset.from_dict({"id": ids, "text": ids})

    sampled = sample_retrieval_queries(task, max_queries=2, max_documents=3, seed=7)
    again = sample_retrieval_queries(task, max_queries=2, max_documents=3, seed=7)
    data = sampled.dataset[subset][split]
    assert data["queries"]["id"] == ["q1", "q2"]
    assert len(data["corpus"]) == 3
    assert data["corpus"]["id"][:2] == ["d1", "d2"]
    assert data["corpus"]["id"] == again.dataset[subset][split]["corpus"]["id"]
    assert sampled.metadata.name != task.metadata.name

    with pytest.raises(ValueError, match="max_documents"):
        sample_retrieval_queries(task, max_queries=2, max_documents=0)


def test_sample_documents_only_preserves_queries_and_all_references() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    original = task.dataset[subset][split]
    ids = ["d1", "d2", "d3", "d4", "d5", "d6"]
    original["corpus"] = Dataset.from_dict({"id": ids, "text": ids})
    original["relevant_docs"] = {"q1": {"d2": 2, "d4": 0}, "q2": {}}
    original["top_ranked"] = {"q1": ["d5", "d2"], "q2": ["d3"]}

    sampled = sample_retrieval_queries(task, max_documents=4)
    data = sampled.dataset[subset][split]
    assert data["corpus"]["id"] == ["d2", "d3", "d4", "d5"]
    assert data["queries"]["id"] == ["q1", "q2"]
    assert data["relevant_docs"] == original["relevant_docs"]
    assert data["top_ranked"] == original["top_ranked"]
    assert original["corpus"]["id"] == ids
    assert sampled.metadata.name != task.metadata.name

    with pytest.raises(ValueError, match="max_documents"):
        sample_retrieval_queries(task, max_documents=3)
    with pytest.raises(ValueError, match="max_queries or max_documents"):
        sample_retrieval_queries(task)


def test_sample_retrieval_queries_refuses_an_aggregate_task() -> None:
    with pytest.raises(NotImplementedError, match="aggregates other tasks.*`tasks`"):
        sample_retrieval_queries(MockAggregatedTask(), max_queries=1)


def test_sample_retrieval_queries_skips_queries_without_candidates() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split]["top_ranked"] = {"q1": [], "q2": ["d2", "d1"]}

    sampled = sample_retrieval_queries(task, max_queries=1)
    data = sampled.dataset[subset][split]
    assert data["queries"]["id"] == ["q2"]
    assert data["top_ranked"] == {"q2": ["d2", "d1"]}
    assert list(data["relevant_docs"]) == ["q2"]


def test_remove_duplicates_moves_judgements_to_the_kept_document() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2", "d3"], "text": ["same doc", "same doc", "other doc"]}
        ),
        "queries": Dataset.from_dict({"id": ["q1", "q2"], "text": ["q one", "q two"]}),
        "relevant_docs": {"q1": {"d1": 1}, "q2": {"d2": 1, "d3": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    data = cleaned.dataset[subset][split]
    assert data["corpus"]["id"] == ["d1", "d3"]
    # q2's judgement for the removed duplicate d2 now points at d1
    assert data["relevant_docs"] == {"q1": {"d1": 1}, "q2": {"d1": 1, "d3": 1}}


def test_remove_duplicates_remaps_judgements_under_the_given_normalization() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2"], "text": ["Same doc!", "same  doc"]}
        ),
        "queries": Dataset.from_dict({"id": ["q1"], "text": ["a query"]}),
        "relevant_docs": {"q1": {"d2": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task, normalization=_alphanumeric)

    data = cleaned.dataset[subset][split]
    assert data["corpus"]["id"] == ["d1"]
    # d2 is only a duplicate under this normalization, so the remap has to use it too
    assert data["relevant_docs"] == {"q1": {"d1": 1}}


def test_remove_duplicates_merges_duplicated_queries() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2"], "text": ["first doc", "second doc"]}
        ),
        "queries": Dataset.from_dict(
            {"id": ["q1", "q2"], "text": ["same query", "same query"]}
        ),
        "relevant_docs": {"q1": {"d1": 1}, "q2": {"d2": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    data = cleaned.dataset[subset][split]
    assert data["queries"]["id"] == ["q1"]
    assert data["relevant_docs"] == {"q1": {"d1": 1, "d2": 1}}


def test_remove_duplicates_keeps_top_ranked_consistent() -> None:
    task = MockRerankingTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2", "d3"], "text": ["same doc", "same doc", "other doc"]}
        ),
        "queries": Dataset.from_dict({"id": ["q1"], "text": ["a query"]}),
        "relevant_docs": {"q1": {"d1": 1}},
        "top_ranked": {"q1": ["d2", "d3", "d1"]},
    }

    cleaned = remove_duplicates(task)

    data = cleaned.dataset[subset][split]
    # d2 is remapped onto d1, which then already occurs in the list
    assert data["top_ranked"] == {"q1": ["d1", "d3"]}


def test_remove_duplicates_refuses_an_unsupported_modality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _classification_task()
    monkeypatch.setattr(
        type(task), "_get_content_columns", lambda _self: {"text": "smell"}
    )

    with pytest.raises(NotImplementedError, match="cannot compare the \\['smell'\\]"):
        remove_duplicates(task)


def test_remove_duplicates_treats_swapped_pairs_as_duplicates_in_sts() -> None:
    task = MockSTSTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["alpha", "beta", "gamma"],
                    "sentence2": ["beta", "alpha", "delta"],
                    "score": [1.0, 3.0, 2.0],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_duplicates(task)

    # ("beta", "alpha") is the same pair as ("alpha", "beta"), so only the first is kept
    assert cleaned.dataset["test"]["sentence1"] == ["alpha", "gamma"]
    assert cleaned.dataset["test"]["score"] == [1.0, 2.0]


def test_remove_duplicates_keeps_swapped_pairs_of_an_order_sensitive_task() -> None:
    task = MockPairClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["alpha", "beta"],
                    "sentence2": ["beta", "alpha"],
                    "labels": [1, 0],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_duplicates(task)

    assert len(cleaned.dataset["test"]) == 2


def test_remove_duplicates_on_one_column_stays_order_sensitive() -> None:
    task = MockSTSTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["alpha", "beta"],
                    "sentence2": ["beta", "alpha"],
                    "score": [1.0, 3.0],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_duplicates(task, columns=["sentence1"])

    assert len(cleaned.dataset["test"]) == 2


def test_remove_duplicates_compares_the_title_as_part_of_the_document() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {
                "id": ["d1", "d2", "d3"],
                "title": ["Alpha", "Beta", "Alpha"],
                "text": ["same body", "same body", "same body"],
            }
        ),
        "queries": Dataset.from_dict({"id": ["q1"], "text": ["a query"]}),
        "relevant_docs": {"q1": {"d1": 1, "d2": 1, "d3": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    data = cleaned.dataset[subset][split]
    # a document is encoded as "title text", so d2 differs from d1 while d3 does not
    assert data["corpus"]["id"] == ["d1", "d2"]
    assert data["relevant_docs"] == {"q1": {"d1": 1, "d2": 1}}


def test_remove_duplicates_compares_queries_that_have_no_title() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1"], "title": ["Alpha"], "text": ["a body"]}
        ),
        # queries carry no title, so they are compared on `text` alone
        "queries": Dataset.from_dict(
            {"id": ["q1", "q2"], "text": ["same query", "same query"]}
        ),
        "relevant_docs": {"q1": {"d1": 1}, "q2": {"d1": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    assert cleaned.dataset[subset][split]["queries"]["id"] == ["q1"]


def test_remove_duplicates_leaves_every_dataset_shape_untouched() -> None:
    for task in (_multilingual_task(), MockRetrievalTask(), MockSTSTask()):
        task.load_data()
        before = repr(task.dataset)

        cleaned = remove_duplicates(task)

        assert cleaned is not task
        assert cleaned.dataset is not task.dataset
        assert repr(task.dataset) == before
        assert task.metadata.name == type(task).metadata.name


def test_remove_duplicates_refuses_an_aggregate_task() -> None:
    task = MockAggregatedTask()

    with pytest.raises(NotImplementedError, match="aggregates other tasks"):
        remove_duplicates(task)

    # the tasks it aggregates are filtered individually
    cleaned = [remove_duplicates(sub_task) for sub_task in task.tasks]
    assert all(
        isinstance(sub_task, type(orig))
        for sub_task, orig in zip(cleaned, task.tasks, strict=True)
    )


def test_remove_duplicates_accepts_any_normalization_callable() -> None:
    task = MockClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "text": ["report-2024", "report-2025", "summary-2024"],
                    "label": [0, 1, 2],
                }
            )
        }
    )
    task.data_loaded = True

    # the presets are conveniences, not the only options: compare on the prefix alone
    cleaned = remove_duplicates(task, normalization=lambda text: text.split("-")[0])

    assert cleaned.dataset["test"]["text"] == ["report-2024", "summary-2024"]


@pytest.mark.parametrize(
    ("name", "filter_name", "expected"),
    [
        ("Task", "remove_duplicates", "Task (remove_duplicates)"),
        (
            "Task (remove_duplicates)",
            "remove_by_text_length",
            "Task (remove_duplicates, remove_by_text_length)",
        ),
        ("Task (remove_duplicates)", "remove_duplicates", "Task (remove_duplicates)"),
        ("Task.v2", "remove_duplicates", "Task.v2 (remove_duplicates)"),
    ],
)
def test_derived_task_name_extends_rather_than_nests(
    name: str, filter_name: str, expected: str
) -> None:
    assert _derived_task_name(name, filter_name) == expected


def test_remove_duplicates_copy_shares_no_mutable_state() -> None:
    task = _multilingual_task()

    cleaned = remove_duplicates(task)

    assert cleaned.hf_subsets is not task.hf_subsets
    assert cleaned.rng_state is not task.rng_state
    assert cleaned.np_rng is not task.np_rng

    # mutating one in place leaves the other alone
    cleaned.hf_subsets.remove("fra")
    assert task.hf_subsets == ["eng", "fra"]


@pytest.mark.parametrize(
    "task_class", [MockAudioClusteringTask, MockVideoClusteringTask]
)
def test_remove_duplicates_handles_non_text_clustering(
    task_class: type[AbsTask],
) -> None:
    task = task_class()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    task.dataset[split] = task.dataset[split].select([0, 0, 1])

    cleaned = remove_duplicates(task)

    assert len(cleaned.dataset[split]) == 2


def test_remove_duplicates_compares_each_retrieval_side_on_its_own_modality() -> None:
    # an any-to-any task holds a different modality on each side: text documents, image queries
    task = MockAny2AnyRetrievalI2TTask()
    _load_or_skip(task)
    subset, split = _retrieval_split(task)
    data = task.dataset[subset][split]
    images = data["queries"]["image"]

    data["corpus"] = Dataset.from_dict(
        {"id": ["d1", "d2"], "text": ["same doc", "same doc"]}
    )
    data["queries"] = Dataset.from_dict(
        {"id": ["q1", "q2"], "image": [images[0], images[0]]},
        features=data["queries"].features,
    )
    data["relevant_docs"] = {"q1": {"d1": 1}, "q2": {"d2": 1}}
    data["top_ranked"] = None

    cleaned = remove_duplicates(task)

    cleaned_data = cleaned.dataset[subset][split]
    # the corpus deduplicates on text, the queries on the hash of their image
    assert cleaned_data["corpus"]["id"] == ["d1"]
    assert cleaned_data["queries"]["id"] == ["q1"]
    assert cleaned_data["relevant_docs"] == {"q1": {"d1": 1}}


def test_remove_duplicates_works_on_conversation_queries() -> None:
    """A conversation query holds a list of turns rather than a string.

    Such a query used to compare as an empty text, making every conversation of a task a duplicate of the first.
    """
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2"], "text": ["first doc", "second doc"]}
        ),
        "queries": Dataset.from_dict(
            {
                "id": ["q1", "q2", "q3"],
                "text": [
                    [{"role": "user", "content": "hello"}],
                    [{"role": "user", "content": "goodbye"}],
                    [{"role": "user", "content": "hello"}],
                ],
            }
        ),
        "relevant_docs": {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d2": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    data = cleaned.dataset[subset][split]
    # q3 repeats q1's turns and is a duplicate of it; q2 says something else and stays
    assert data["queries"]["id"] == ["q1", "q2"]
    assert data["relevant_docs"] == {"q1": {"d1": 1, "d2": 1}, "q2": {"d2": 1}}


def test_remove_duplicates_works_on_conversations_with_instructions() -> None:
    """An instruction cannot be appended to the list of turns a conversation arrives as, which used to raise."""
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2"], "text": ["first doc", "second doc"]}
        ),
        "queries": Dataset.from_dict(
            {
                "id": ["q1", "q2"],
                "text": [
                    [{"role": "user", "content": "hello"}],
                    [{"role": "user", "content": "hello"}],
                ],
                "instruction": ["find papers", "find news"],
            }
        ),
        "relevant_docs": {"q1": {"d1": 1}, "q2": {"d2": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    # the instruction is part of the query, and a conversation cannot have one appended to its turns
    assert cleaned.dataset[subset][split]["queries"]["id"] == ["q1", "q2"]


def test_remove_duplicates_works_on_instruction_queries() -> None:
    """Queries sharing a text but carrying different instructions are different queries."""
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {"id": ["d1", "d2"], "text": ["first doc", "second doc"]}
        ),
        "queries": Dataset.from_dict(
            {
                "id": ["q1", "q2"],
                "text": ["same query", "same query"],
                "instruction": ["find papers", "find news"],
            }
        ),
        "relevant_docs": {"q1": {"d1": 1}, "q2": {"d2": 1}},
        "top_ranked": None,
    }

    cleaned = remove_duplicates(task)

    assert cleaned.dataset[subset][split]["queries"]["id"] == ["q1", "q2"]


def test_remove_duplicates_works_on_the_older_retrieval_layout() -> None:
    """Some tasks still load their data as a separate corpus, queries and judgements.

    A filter converts that layout on its own copy, the way evaluation does, rather than crash on it.
    """
    task = MockRetrievalTask()
    task.corpus = {"test": {"d1": "same doc", "d2": "same doc"}}
    task.queries = {"test": {"q1": "a query"}}
    task.relevant_docs = {"test": {"q1": {"d2": 1}}}
    task.data_loaded = True

    cleaned = remove_duplicates(task)

    data = cleaned.dataset["default"]["test"]
    assert data["corpus"]["id"] == ["d1"]
    assert data["relevant_docs"] == {"q1": {"d1": 1}}


def _create_texts_task(texts: list[str | None]) -> MockClassificationTask:
    task = MockClassificationTask()
    task.dataset = DatasetDict(
        {"test": Dataset.from_dict({"text": texts, "label": list(range(len(texts)))})}
    )
    task.data_loaded = True
    return task


@pytest.mark.parametrize(
    ("min_length", "texts", "expected"),
    [
        # empty, whitespace-only and missing texts are all empty once stripped
        (1, ["", "   ", None, "hi", " hello there "], ["hi", " hello there "]),
        (3, ["", "   ", None, "hi", " hello there "], [" hello there "]),
        # characters are counted in any script, and the full-width space is whitespace too
        (1, ["\u3000", "\u4f60\u597d"], ["\u4f60\u597d"]),
    ],
)
def test_remove_by_text_length_removes_texts_outside_the_bounds(
    min_length: int, texts: list[str | None], expected: list[str]
) -> None:
    task = _create_texts_task(texts)

    cleaned = remove_by_text_length(task, min_length=min_length)

    assert cleaned.dataset["test"]["text"] == expected
    assert cleaned.metadata.name == "MockClassificationTask (remove_by_text_length)"


def test_remove_by_text_length_measures_with_the_given_length_fn() -> None:
    task = _create_texts_task(["incomprehensibilities", "three short words"])

    cleaned = remove_by_text_length(
        task, min_length=3, length_fn=lambda t: len(t.split())
    )

    assert cleaned.dataset["test"]["text"] == ["three short words"]


def test_remove_by_text_length_removes_a_pair_with_either_side_short() -> None:
    task = MockPairClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentence1": ["long enough", "", "long enough"],
                    "sentence2": ["long enough", "long enough", " "],
                    "labels": [1, 0, 1],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_by_text_length(task, min_length=1)

    assert cleaned.dataset["test"]["labels"] == [1]


def test_remove_by_text_length_applies_within_a_row_of_a_clustering_task() -> None:
    task = MockClusteringTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {"sentences": [["long enough", "", "also long"]], "labels": [[0, 1, 2]]}
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_by_text_length(task, min_length=1)

    row = cleaned.dataset["test"][0]
    assert row["sentences"] == ["long enough", "also long"]
    assert row["labels"] == [0, 2]


def test_remove_by_text_length_measures_only_the_text_of_a_multimodal_task() -> None:
    task = MockImageTextPairClassificationTask()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    captions = ["", *task.dataset[split]["caption"][1:]]
    task.dataset[split] = (
        task.dataset[split].remove_columns("caption").add_column("caption", captions)
    )

    cleaned = remove_by_text_length(task, min_length=1)

    assert len(cleaned.dataset[split]) == len(task.dataset[split]) - 1


def test_remove_by_text_length_refuses_a_task_without_text() -> None:
    task = MockImageClassificationTask()

    with pytest.raises(ValueError, match="only applies to \\['text'\\]"):
        remove_by_text_length(task, min_length=1)


def test_remove_by_text_length_raises_for_a_column_that_is_not_text() -> None:
    task = MockImageTextPairClassificationTask()
    _load_or_skip(task)

    with pytest.raises(KeyError, match="image"):
        remove_by_text_length(task, min_length=1, columns=["image"])


def test_remove_by_text_length_measures_a_document_as_its_title_and_text() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict(
            {
                "id": ["d1", "d2", "d3"],
                "title": ["", "A title", ""],
                "text": ["a long body", "", " "],
            }
        ),
        "queries": Dataset.from_dict({"id": ["q1", "q2"], "text": ["q one", "q two"]}),
        "relevant_docs": {"q1": {"d1": 1, "d3": 1}, "q2": {"d3": 1}},
        "top_ranked": None,
    }

    cleaned = remove_by_text_length(task, min_length=1)

    data = cleaned.dataset[subset][split]
    # an empty title or body alone does not make a document short, only both together
    assert data["corpus"]["id"] == ["d1", "d2"]
    # q2 lost its only relevant document, so it can no longer be scored
    assert data["queries"]["id"] == ["q1"]
    assert data["relevant_docs"] == {"q1": {"d1": 1}}


def test_remove_by_text_length_drops_a_query_left_with_zero_judgements() -> None:
    task = MockRetrievalTask()
    task.load_data()
    subset, split = _retrieval_split(task)
    task.dataset[subset][split] = {
        "corpus": Dataset.from_dict({"id": ["d1", "d2"], "text": ["a long body", ""]}),
        "queries": Dataset.from_dict(
            {"id": ["q1", "q2", "q3"], "text": ["q one", "q two", "q three"]}
        ),
        "relevant_docs": {
            "q1": {"d1": 1, "d2": 0},
            "q2": {"d1": 0, "d2": 1},
            "q3": {"d1": 0},
        },
        "top_ranked": {"q1": ["d1", "d2"], "q2": ["d2", "d1"], "q3": ["d1"]},
    }

    cleaned = remove_by_text_length(task, min_length=1)

    data = cleaned.dataset[subset][split]
    # q2 only keeps d1, which it judges as not relevant, so no model could score on it
    # q3 never had a relevant document, so cleaning did not change it and it is kept
    assert data["queries"]["id"] == ["q1", "q3"]
    assert data["relevant_docs"] == {"q1": {"d1": 1}, "q3": {"d1": 0}}
    assert data["top_ranked"] == {"q1": ["d1"], "q3": ["d1"]}


def test_remove_by_text_length_leaves_the_non_text_side_of_a_retrieval_task() -> None:
    task = MockAny2AnyRetrievalI2TTask()
    _load_or_skip(task)
    subset, split = _retrieval_split(task)
    data = task.dataset[subset][split]
    n_queries = len(data["queries"])
    data["corpus"] = Dataset.from_dict({"id": ["d1", "d2"], "text": ["a doc", ""]})
    data["relevant_docs"] = {query_id: {"d1": 1} for query_id in data["queries"]["id"]}
    data["top_ranked"] = None

    cleaned = remove_by_text_length(task, min_length=1)

    cleaned_data = cleaned.dataset[subset][split]
    assert cleaned_data["corpus"]["id"] == ["d1"]
    # the image queries have no text to measure, so they are all kept
    assert len(cleaned_data["queries"]) == n_queries


def test_remove_by_text_length_keeps_an_entry_combining_text_with_an_image() -> None:
    task = MockAny2AnyRetrievalT2ITask()
    _load_or_skip(task)
    # a text-to-(image and text) task, e.g. document pages with their extracted text
    task.metadata = task.metadata.model_copy(update={"category": "t2it"})
    subset, split = _retrieval_split(task)
    data = task.dataset[subset][split]
    data["corpus"] = data["corpus"].add_column("text", ["", "a caption"])
    data["queries"] = Dataset.from_dict({"id": ["q1", "q2"], "text": ["a query", ""]})
    data["relevant_docs"] = {
        "q1": {data["corpus"]["id"][0]: 1},
        "q2": {data["corpus"]["id"][1]: 1},
    }
    data["top_ranked"] = None

    cleaned = remove_by_text_length(task, min_length=1)

    cleaned_data = cleaned.dataset[subset][split]
    # the document's image is content in its own right, so an empty text does not make it empty
    assert cleaned_data["corpus"]["id"] == data["corpus"]["id"]
    assert cleaned_data["queries"]["id"] == ["q1"]


def test_remove_by_image_size_removes_images_under_min_size() -> None:
    task = MockImageClassificationTask()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    data = task.dataset[split]
    image = data["image"][0]
    task.dataset[split] = Dataset.from_dict(
        {"image": [image, image.resize((100, 1))], "label": [0, 1]},
        features=data.features,
    )

    cleaned = remove_by_image_size(task, min_size=2)

    assert cleaned.dataset[split]["label"] == [0]
    assert cleaned.metadata.name == "MockImageClassification (remove_by_image_size)"


def test_remove_by_audio_duration_removes_clips_under_min_seconds() -> None:
    task = MockAudioClassification()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    # the mock's clips last one and two seconds
    cleaned = remove_by_audio_duration(task, min_seconds=1.5)

    assert len(cleaned.dataset[split]) == len(task.dataset[split]) - 1


@pytest.mark.parametrize(("min_seconds", "expected"), [(0.5, 2), (2.0, 0)])
def test_remove_by_video_duration_removes_videos_under_min_seconds(
    min_seconds: float, expected: int
) -> None:
    task = MockVideoClassification()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    # the mock's videos last one second
    cleaned = remove_by_video_duration(task, min_seconds=min_seconds)

    assert len(cleaned.dataset[split]) == expected


def test_remove_by_image_size_does_not_order_the_sides_of_a_symmetric_task() -> None:
    """Ordering the sides of a pair only matters when comparing rows, and images cannot be ordered."""
    task = MockVisualSTSTask()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    data = task.dataset[split]
    image = data["sentence1"][0]
    task.dataset[split] = Dataset.from_dict(
        {"sentence1": [image], "sentence2": [image.resize((50, 50))], "score": [1.0]},
        features=data.features,
    )

    cleaned = remove_by_image_size(task, min_size=1)

    assert len(cleaned.dataset[split]) == 1


def test_remove_by_image_size_measures_with_the_given_size_fn() -> None:
    task = MockImageClassificationTask()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    data = task.dataset[split]
    image = data["image"][0]
    task.dataset[split] = Dataset.from_dict(
        {"image": [image, image.resize((20, 20))], "label": [0, 1]},
        features=data.features,
    )

    cleaned = remove_by_image_size(
        task, min_size=1000, size_fn=lambda image: image.width * image.height
    )

    # both images are wider than the default threshold would ask, but one covers only 400 pixels
    assert cleaned.dataset[split]["label"] == [0]


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"max_length": 5}, ["short"]),
        ({"min_length": 6}, ["a much longer text"]),
        ({"min_length": 3, "max_length": 10}, ["short"]),
    ],
)
def test_remove_by_text_length_takes_either_bound(
    bounds: dict[str, int], expected: list[str]
) -> None:
    task = _create_texts_task(["short", "a much longer text"])

    cleaned = remove_by_text_length(task, **bounds)

    assert cleaned.dataset["test"]["text"] == expected


def test_remove_by_text_length_needs_a_bound() -> None:
    task = _create_texts_task(["a text"])

    with pytest.raises(ValueError, match="needs a bound"):
        remove_by_text_length(task)


def test_remove_by_text_length_refuses_bounds_no_sample_can_meet() -> None:
    task = _create_texts_task(["a text"])

    with pytest.raises(ValueError, match="above max_length"):
        remove_by_text_length(task, min_length=10, max_length=5)


def test_remove_by_audio_duration_removes_clips_over_max_seconds() -> None:
    task = MockAudioClassification()
    _load_or_skip(task)
    split = next(iter(task.dataset))

    # the mock's clips last one and two seconds
    cleaned = remove_by_audio_duration(task, max_seconds=1.5)

    assert len(cleaned.dataset[split]) == len(task.dataset[split]) - 1


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        # 10 texts of 1 to 10 characters, so the 0.2 quantile is 2.8 and the 0.8 one is 8.2
        ({"min_quantile": 0.2}, 8),
        ({"max_quantile": 0.8}, 8),
        ({"min_quantile": 0.2, "max_quantile": 0.8}, 6),
        # a size and a quantile can bound the two ends
        ({"min_length": 3, "max_quantile": 0.8}, 6),
    ],
)
def test_remove_by_text_length_takes_a_quantile_bound(
    bounds: dict[str, float], expected: int
) -> None:
    task = _create_texts_task(["x" * n for n in range(1, 11)])

    cleaned = remove_by_text_length(task, **bounds)

    assert len(cleaned.dataset["test"]) == expected


def test_remove_by_text_length_takes_the_quantile_of_each_subset() -> None:
    task = _multilingual_task()
    for subset, lengths in (("eng", range(1, 11)), ("fra", range(100, 110))):
        task.dataset[subset] = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {"text": ["x" * n for n in lengths], "label": list(lengths)}
                )
            }
        )

    cleaned = remove_by_text_length(task, min_quantile=0.5)

    # each subset is filtered against its own distribution, not a shared threshold
    for subset in ("eng", "fra"):
        assert len(cleaned.dataset[subset]["test"]) == 5


def test_remove_by_text_length_refuses_a_quantile_outside_zero_to_one() -> None:
    task = _create_texts_task(["a text"])

    with pytest.raises(ValueError, match="quantile between 0 and 1"):
        remove_by_text_length(task, min_quantile=5)


def test_remove_by_text_length_refuses_a_bound_given_twice() -> None:
    task = _create_texts_task(["a text"])

    with pytest.raises(ValueError, match="both `min_length` and `min_quantile`"):
        remove_by_text_length(task, min_length=3, min_quantile=0.05)


def test_remove_train_leakage_removes_the_samples_that_appear_in_train() -> None:
    task = _classification_task()

    cleaned = remove_train_leakage(task)

    # the test rows repeating a train text go, whatever their label, and the train split stays as it is
    assert cleaned.dataset["test"]["text"] == ["hi", "long text"]
    assert cleaned.dataset["train"]["text"] == ["a shared text", "train only"]


def test_remove_train_leakage_can_compare_within_each_subset() -> None:
    task = _multilingual_task()
    for subset in ("eng", "fra"):
        task.dataset[subset]["train"] = Dataset.from_dict(
            {"text": ["duplicated" if subset == "eng" else "other"], "label": [0]}
        )

    cleaned = remove_train_leakage(task, pool_subsets=False)

    assert len(cleaned.dataset["eng"]["test"]) == 0
    assert len(cleaned.dataset["fra"]["test"]) == 2


def test_remove_train_leakage_uses_the_split_the_task_trains_on() -> None:
    task = _classification_task()
    task.dataset["training"] = task.dataset.pop("train")
    task.train_split = "training"

    cleaned = remove_train_leakage(task)

    assert cleaned.dataset["test"]["text"] == ["hi", "long text"]


def test_remove_train_leakage_applies_within_a_row_of_a_clustering_task() -> None:
    task = MockClusteringTask()
    task.dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"sentences": [["leaked"]], "labels": [[0]]},
            ),
            "test": Dataset.from_dict(
                {"sentences": [["leaked", "its own"]], "labels": [[0, 1]]},
            ),
        }
    )
    task.data_loaded = True

    cleaned = remove_train_leakage(task)

    row = cleaned.dataset["test"][0]
    assert row["sentences"] == ["its own"]
    assert row["labels"] == [1]


def test_remove_train_leakage_counts_a_swapped_pair_of_a_symmetric_task() -> None:
    task = MockSTSTask()
    task.dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"sentence1": ["alpha"], "sentence2": ["beta"], "score": [1.0]}
            ),
            "test": Dataset.from_dict(
                {
                    "sentence1": ["beta", "gamma"],
                    "sentence2": ["alpha", "delta"],
                    "score": [1.0, 2.0],
                }
            ),
        }
    )
    task.data_loaded = True

    cleaned = remove_train_leakage(task)

    # ("beta", "alpha") is the train pair swapped, which an STS model sees as the same sample
    assert cleaned.dataset["test"]["sentence1"] == ["gamma"]


def test_remove_train_leakage_refuses_a_retrieval_task() -> None:
    task = MockRetrievalTask()

    with pytest.raises(NotImplementedError, match="shares its corpus between splits"):
        remove_train_leakage(task)


def test_remove_train_leakage_raises_without_a_train_split() -> None:
    task = _create_texts_task(["a text"])

    with pytest.raises(
        ValueError, match=r"\['train'\] split of 'MockClassificationTask'"
    ):
        remove_train_leakage(task)


def test_remove_train_leakage_compares_non_text_by_content() -> None:
    task = MockImageClassificationTask()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    data = task.dataset[split]
    task.dataset = DatasetDict({"train": data.select([0]), split: data})

    cleaned = remove_train_leakage(task)

    # the first image is in train, so only the others survive
    assert len(cleaned.dataset[split]) == len(data) - 1


def test_remove_duplicates_can_take_a_reference_split() -> None:
    task = _classification_task()

    cleaned = remove_duplicates(task, reference_splits=["train"])

    # what train holds goes, and so does the repeat the test split holds of its own
    assert cleaned.dataset["test"]["text"] == ["hi", "long text"]
    assert cleaned.dataset["train"]["text"] == ["a shared text", "train only"]


def test_remove_duplicates_refuses_reference_splits_on_a_retrieval_task() -> None:
    task = MockRetrievalTask()

    with pytest.raises(NotImplementedError, match="shares its corpus between splits"):
        remove_duplicates(task, reference_splits=["test"])
    assert not task.data_loaded

    task.load_data()
    with pytest.raises(NotImplementedError, match="shares its corpus between splits"):
        remove_duplicates(task, reference_splits=["test"])


def test_remove_duplicates_allows_empty_reference_splits_on_a_retrieval_task() -> None:
    task = MockRetrievalTask()
    task.load_data()

    cleaned = remove_duplicates(task, reference_splits=[])

    assert cleaned.data_loaded
    assert set(cleaned.dataset["default"]) == set(task.dataset["default"])


def test_remove_duplicates_pools_the_reference_of_every_subset() -> None:
    task = _multilingual_task()
    task.dataset["eng"]["train"] = Dataset.from_dict(
        {"text": ["duplicated"], "label": [0]}
    )
    task.dataset["fra"]["train"] = Dataset.from_dict({"text": ["other"], "label": [0]})

    own = remove_duplicates(
        task, reference_splits=["train"], pool_subsets=False, subsets=["fra"]
    )
    pooled = remove_duplicates(task, reference_splits=["train"], subsets=["fra"])

    # "duplicated" only leaks into fra once eng's train split is pooled in
    assert len(own.dataset["fra"]["test"]) == 1
    assert len(pooled.dataset["fra"]["test"]) == 0


def test_remove_train_leakage_pools_the_subsets_by_default() -> None:
    task = _multilingual_task()
    task.dataset["eng"]["train"] = Dataset.from_dict(
        {"text": ["duplicated"], "label": [0]}
    )
    task.dataset["fra"]["train"] = Dataset.from_dict({"text": ["other"], "label": [0]})

    cleaned = remove_train_leakage(task, subsets=["fra"])

    assert len(cleaned.dataset["fra"]["test"]) == 0


def test_remove_conflicting_labels_removes_every_copy_of_a_contradicted_text() -> None:
    task = MockClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "text": ["same", "same", "clear", " agrees ", "agrees"],
                    "label": [0, 1, 0, 2, 2],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_conflicting_labels(task)

    # both copies of the contradicted text go, and the two that agree once stripped stay
    assert cleaned.dataset["test"]["text"] == ["clear", " agrees ", "agrees"]


def test_remove_conflicting_labels_reads_a_list_of_labels_as_a_set() -> None:
    task = MockMultilabelClassification()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "text": ["reordered", "reordered", "differs", "differs"],
                    "label": [[0, 1], [1, 0], [0, 1], [0, 2]],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_conflicting_labels(task)

    assert cleaned.dataset["test"]["text"] == ["reordered", "reordered"]


def test_remove_conflicting_labels_filters_each_split_on_its_own() -> None:
    task = MockClassificationTask()
    task.dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"text": ["shared", "conflicts", "conflicts"], "label": [0, 0, 1]}
            ),
            "test": Dataset.from_dict({"text": ["shared"], "label": [1]}),
        }
    )
    task.data_loaded = True

    cleaned = remove_conflicting_labels(task)

    # "conflicts" carries both labels within train, while "shared" differs only between splits, which
    # `remove_train_leakage` is the filter for
    assert cleaned.dataset["train"]["text"] == ["shared"]
    assert cleaned.dataset["test"]["text"] == ["shared"]


def test_remove_conflicting_labels_applies_within_a_row_of_a_clustering_task() -> None:
    task = MockClusteringTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentences": [["two clusters", "two clusters", "its own"]],
                    "labels": [[0, 1, 0]],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_conflicting_labels(task)

    row = cleaned.dataset["test"][0]
    assert row["sentences"] == ["its own"]
    assert row["labels"] == [0]


def test_remove_conflicting_labels_refuses_a_continuous_score() -> None:
    task = MockRegressionTask()

    with pytest.raises(NotImplementedError, match="continuous scale"):
        remove_conflicting_labels(task)


def test_remove_conflicting_labels_needs_a_label_column() -> None:
    task = MockSTSTask()

    with pytest.raises(ValueError, match="declares no `label_column_name`"):
        remove_conflicting_labels(task)


def test_remove_conflicting_labels_compares_non_text_by_content() -> None:
    task = MockImageClassificationTask()
    _load_or_skip(task)
    split = next(iter(task.dataset))
    data = task.dataset[split]
    task.dataset[split] = Dataset.from_dict(
        {
            "image": [data["image"][0], data["image"][0], data["image"][1]],
            "label": [0, 1, 0],
        },
        features=data.features,
    )

    cleaned = remove_conflicting_labels(task)

    # the repeated image carries both labels, so neither copy can be the right one
    assert cleaned.dataset[split]["label"] == [0]


def test_remove_unlabeled_removes_the_samples_without_a_label() -> None:
    task = MockClassificationTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "text": [
                        "labelled",
                        "none",
                        "not a number",
                        "contradicted",
                        "contradicted",
                    ],
                    "label": [0, None, float("nan"), 1, 2],
                }
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_unlabeled(task)

    # a None and a NaN are both missing labels; a contradiction is for `remove_conflicting_labels`
    assert cleaned.dataset["test"]["text"] == [
        "labelled",
        "contradicted",
        "contradicted",
    ]


def test_remove_unlabeled_reads_an_empty_list_of_labels_as_none() -> None:
    task = MockMultilabelClassification()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {"text": ["labelled", "empty"], "label": [[0, 1], []]}
            )
        }
    )
    task.data_loaded = True

    cleaned = remove_unlabeled(task)

    assert cleaned.dataset["test"]["text"] == ["labelled"]
