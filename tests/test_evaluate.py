import json
import logging
import shutil
from copy import copy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import sentence_transformers
from datasets.exceptions import DatasetNotFoundError
from torch.utils.data import DataLoader

import mteb
from mteb import SentenceTransformerEncoderWrapper
from mteb.abstasks.abstask import AbsTask
from mteb.cache import ResultCache
from mteb.evaluate import _sanitize_model
from mteb.mocks import (
    MOCK_MAEB_TASK_GRID,
    MOCK_MULTIMODAL_TASKS,
    MOCK_MVEB_TASK_GRID,
    MOCK_TASK_TEST_GRID_MONOLINGUAL,
)
from mteb.mocks.mock_tasks import (
    MockAggregatedTask,
    MockClassificationTask,
    MockMultilingualClassificationTask,
    MockMultilingualRetrievalTask,
    MockRetrievalTask,
)
from mteb.models import ModelMeta, MultiVectorWrapper, SparseEncoderWrapper
from mteb.models.model_implementations.random_baseline import RandomEncoderBaseline
from mteb.models.model_meta import ScoringFunction
from mteb.models.models_protocols import EncoderProtocol
from mteb.results.task_result import TaskResult
from mteb.timing import TimingStack
from mteb.types import Array, BatchedInput, OutputDType
from tests.mock_models import MockSentenceTransformer

mock_classification = (MockSentenceTransformer(), MockClassificationTask(), 1)
mock_retrieval = (
    MockSentenceTransformer(),
    MockRetrievalTask(),
    pytest.approx(0.63093),
)


encoder_cases = [
    (
        sentence_transformers.SentenceTransformer,
        SentenceTransformerEncoderWrapper,
        "dense",
    ),
]
if hasattr(sentence_transformers, "SparseEncoder"):
    encoder_cases.append(
        (sentence_transformers.SparseEncoder, SparseEncoderWrapper, "sparse")
    )
if hasattr(sentence_transformers, "MultiVectorEncoder"):
    encoder_cases.append(
        (
            sentence_transformers.MultiVectorEncoder,
            MultiVectorWrapper,
            "late-interaction",
        )
    )


@pytest.mark.parametrize(("encoder", "wrapper", "model_type"), encoder_cases)
def test_sanitize_model(
    encoder: type,
    wrapper: type[
        SentenceTransformerEncoderWrapper | SparseEncoderWrapper | MultiVectorWrapper
    ],
    model_type: str,
):
    # Keep both isinstance checks true even on versions with separate encoder classes.
    class MockEncoder(MockSentenceTransformer, encoder):
        truncate_dim = None

        def get_max_seq_length(self):
            return 10

    model = MockEncoder()
    wrapped, meta = _sanitize_model(model)

    assert isinstance(wrapped, wrapper)
    assert wrapped.model is model
    assert meta.model_type == [model_type]


@pytest.mark.parametrize(
    ("model", "task", "expected_score"),
    [mock_classification, mock_retrieval],
    ids=["mock_classification", "mock_retrieval"],
)
def test_evaluate(model: EncoderProtocol, task: AbsTask, expected_score: float):
    results = mteb.evaluate(model, task, cache=None, co2_tracker=False)

    assert len(results) == 1, "should return exactly one result"
    result = results[0]

    assert result.task_name == task.metadata.name, "results should match the task"
    assert set(result.eval_splits) == set(task.eval_splits), "splits should match task."
    assert result.get_score() == expected_score, (
        "main score should match the expected value"
    )


@pytest.mark.parametrize(
    ("model", "tasks"),
    [(MockSentenceTransformer(), [MockClassificationTask(), MockRetrievalTask()])],
    ids=["mock_clf_and_retrieval"],
)
def test_evaluate_w_multiple_tasks(model: EncoderProtocol, tasks: list[AbsTask]):
    results = mteb.evaluate(model, tasks, cache=None, co2_tracker=False)
    assert len(results) == len(tasks), "should return exactly one result per task"


@pytest.mark.parametrize("num_proc", [None, 1])
def test_evaluate_task_iterator(num_proc: int | None):
    tasks = [MockClassificationTask(), MockRetrievalTask()]
    results = mteb.evaluate(
        MockSentenceTransformer(),
        iter(tasks),
        cache=None,
        co2_tracker=False,
        num_proc=num_proc,
    )

    assert [result.task_name for result in results] == [
        task.metadata.name for task in tasks
    ]
    assert [result.get_score() for result in results] == pytest.approx([1, 0.63093])


def test_evaluate_w_no_tasks():
    model = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(model, [], cache=None)

    assert results.task_results == []
    assert results.model_name == model.mteb_model_meta.name
    assert results.model_revision == model.mteb_model_meta.revision


@pytest.mark.parametrize(
    ("model", "task", "expected_score"),
    [mock_classification],
    ids=["mock_classification"],
)
def test_evaluate_with_cache(
    model: EncoderProtocol, task: AbsTask, expected_score: float, tmp_path: Path
):
    cache = ResultCache(tmp_path)
    results = mteb.evaluate(model, task, cache=cache, co2_tracker=False)

    # Check if the cache is created
    path = cache.get_task_result_path(
        task.metadata.name,
        results.model_name.replace("/", "__"),
        results.model_revision,
    )
    model_meta_path = path.parent / "model_meta.json"
    assert path.exists(), "cache file should exist"
    assert path.is_file(), "cache path should be a file"
    assert path.suffix == ".json", "cache file should be a json file"
    assert model_meta_path.exists(), "no model meta path is saved"

    result = results[0]
    assert result.task_name == task.metadata.name, "results should match the task"
    assert set(result.eval_splits) == set(task.eval_splits), "splits should match task."
    assert result.get_score() == expected_score, (
        "main score should match the expected value"
    )

    # test cache re-use
    cached_results = mteb.evaluate(
        model, task, cache=cache, overwrite_strategy="only-cache"
    )
    cached_result = cached_results[0]
    assert cached_result.task_name == task.metadata.name, (
        "results should match the task"
    )
    assert cached_result.get_score() == expected_score, (
        "main score should match the expected value"
    )


def _unnamed_encoder(vocab: list[str]) -> RandomEncoderBaseline:
    """An encoder without a name that counts the words in `vocab`."""

    class UnnamedEncoder(RandomEncoderBaseline):
        def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> Array:
            texts = [text for batch in inputs for text in batch["text"]]
            return np.array(
                [
                    [text.lower().split().count(word) for word in vocab]
                    for text in texts
                ],
                dtype=np.float32,
            )

    model = UnnamedEncoder("unnamed", revision=None)
    model.mteb_model_meta = ModelMeta.create_empty(
        overwrites=dict(similarity_fn_name=ScoringFunction.COSINE, modalities=["text"])
    )
    return model


def _saved_sentence_transformer(
    path: Path, vocab: list[str]
) -> sentence_transformers.SentenceTransformer:
    """Save and reload a model, which leaves its model card without a name."""
    from sentence_transformers.models import BoW

    sentence_transformers.SentenceTransformer(modules=[BoW(vocab)]).save(str(path))
    return sentence_transformers.SentenceTransformer(str(path))


@pytest.mark.parametrize("encode_kwargs", [{}, {"precision": "float32"}])
@pytest.mark.parametrize("kind", ["sentence_transformer", "encoder"])
def test_unnamed_models_do_not_share_cached_results(
    tmp_path: Path, kind: str, encode_kwargs: dict[str, Any]
):
    if kind == "encoder":
        first = _unnamed_encoder(["a", "another"])
        second = _unnamed_encoder(["sentence"])
    else:
        first = _saved_sentence_transformer(tmp_path / "run-A", ["a", "another"])
        second = _saved_sentence_transformer(tmp_path / "run-B", ["sentence"])
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path / "cache")

    def score(
        model: RandomEncoderBaseline | sentence_transformers.SentenceTransformer,
        cache: ResultCache | None,
    ) -> float:
        return mteb.evaluate(
            model, task, cache=cache, encode_kwargs=encode_kwargs, co2_tracker=False
        )[0].get_score()

    expected = score(second, cache=None)
    assert score(first, cache=cache) != expected
    assert score(second, cache=cache) == expected
    # the latest scores are still saved for `ResultCache`
    saved = cache.load_results(load_experiments="match_name")
    assert saved[0][0].get_score() == pytest.approx(expected, abs=1e-5)


def test_unnamed_model_does_not_resume_cached_splits(tmp_path: Path):
    cache = ResultCache(tmp_path)
    val, both = MockRetrievalTask().filter_eval_splits(["val"]), MockRetrievalTask()
    mteb.evaluate(
        _unnamed_encoder(["a", "another"]), val, cache=cache, co2_tracker=False
    )

    model = _unnamed_encoder(["sentence"])
    expected = mteb.evaluate(model, both, cache=None, co2_tracker=False)[0]
    result = mteb.evaluate(model, both, cache=cache, co2_tracker=False)[0]
    assert result.scores == expected.scores


@pytest.mark.parametrize("overwrite_strategy", ["only-cache", "never"])
@pytest.mark.parametrize("task", [MockRetrievalTask(), MockAggregatedTask()])
def test_unnamed_model_raises_when_cached_results_are_required(
    tmp_path: Path, task: AbsTask, overwrite_strategy: str
):
    model = _unnamed_encoder(["a", "another"])
    cache = ResultCache(tmp_path)
    mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    saved = {path: path.read_text() for path in tmp_path.rglob("*.json")}

    with pytest.raises(ValueError, match="the model has no name"):
        mteb.evaluate(model, task, cache=cache, overwrite_strategy=overwrite_strategy)
    assert {path: path.read_text() for path in tmp_path.rglob("*.json")} == saved


def test_unnamed_model_with_a_revision_uses_the_cache(tmp_path: Path):
    model = _unnamed_encoder(["a", "another"])
    model.mteb_model_meta = model.mteb_model_meta.model_copy(
        update={"revision": "run-A"}
    )
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path)

    result = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]
    cached = mteb.evaluate(model, task, cache=cache, overwrite_strategy="only-cache")[0]
    assert cached.get_score() == pytest.approx(result.get_score(), abs=1e-5)


def test_naming_a_model_enables_the_cache(tmp_path: Path):
    model = _saved_sentence_transformer(tmp_path / "run", ["sentence"])
    model.model_card_data.model_name = "my-org/run"
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path / "cache")

    result = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]
    cached = mteb.evaluate(model, task, cache=cache, overwrite_strategy="only-cache")[0]
    assert cached.get_score() == pytest.approx(result.get_score(), abs=1e-5)


def test_evaluate_with_overwrite_strategy_never(tmp_path: Path):
    model = MockSentenceTransformer()
    task = MockClassificationTask()
    cache = ResultCache(tmp_path)

    # First run should run evaluation and write to cache
    results = mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    path = cache.get_task_result_path(
        task.metadata.name,
        results.model_name.replace("/", "__"),
        results.model_revision,
    )
    assert path.exists(), "cache file should be written"
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    dummy_score = 999.0
    for split in data["scores"]:
        for score_dict in data["scores"][split]:
            score_dict["main_score"] = dummy_score

    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f)

    initial_mtime = path.stat().st_mtime

    # Second run with "never" should load from cache and NOT overwrite it
    never_results = mteb.evaluate(
        model, task, cache=cache, overwrite_strategy="never", co2_tracker=False
    )

    assert never_results[0].get_score() == dummy_score
    assert path.stat().st_mtime == initial_mtime
    with Path(path).open("r", encoding="utf-8") as f:
        assert json.load(f)["scores"]["test"][0]["main_score"] == dummy_score

    # Third run with an empty cache should run and write to cache
    cache_empty = ResultCache(tmp_path / "empty")
    results_empty = mteb.evaluate(
        model, task, cache=cache_empty, overwrite_strategy="never", co2_tracker=False
    )
    assert len(results_empty.task_results) == 1
    empty_path = cache_empty.get_task_result_path(
        task.metadata.name,
        results_empty.model_name.replace("/", "__"),
        results_empty.model_revision,
    )
    assert empty_path.exists()


@pytest.mark.parametrize(
    ("model", "task", "expected_score", "splits"),
    [
        (MockSentenceTransformer(), MockClassificationTask(), 1, ["train"])
    ],  # default split is "test" so this will run "train" and then ["test", "train"], also means that expected score can be different
    ids=["mock_classification"],
)
def test_evaluate_w_missing_splits(
    model: EncoderProtocol,
    task: AbsTask,
    expected_score: float,
    splits: list[str],
    tmp_path: Path,
):
    cache = ResultCache(tmp_path)

    task._eval_splits = splits
    # ^ eq. to mteb.get_task("name", splits=[...])

    results = mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    result = results[0]

    assert set(result.eval_splits) == set(splits)
    task._eval_splits = list(set(list(task.metadata.eval_splits) + splits))
    results = mteb.evaluate(model, task, cache=cache)
    updated = results[0]

    assert set(updated.eval_splits) != set(result.eval_splits)
    assert set(updated.eval_splits).issuperset(set(task.metadata.eval_splits))

    assert updated.task_name == task.metadata.name, "results should match the task"
    assert updated.get_score() == expected_score, (
        "main score should match the expected value"
    )


@pytest.mark.parametrize(
    "task", [MockClassificationTask()], ids=["mock_classification"]
)
def test_cache_hit(task: AbsTask):
    """Test that evaluating with 'only-cache' raises an error when there are no cache hit."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    with pytest.raises(
        ValueError,
        match="overwrite_strategy is set to 'only-cache'",
    ):
        mteb.evaluate(model, task, overwrite_strategy="only-cache")


@pytest.mark.parametrize(
    ("model", "task", "expected_score"),
    [(MockSentenceTransformer(), MockMultilingualRetrievalTask(), 0.63093)],
    ids=["mock_retrieval"],
)
def test_evaluate_w_missing_subset(
    model: EncoderProtocol, task: AbsTask, expected_score: float, tmp_path: Path
):
    cache = ResultCache(tmp_path)

    hf_subsets = list(task.hf_subsets)
    task.hf_subsets = hf_subsets[:-1]
    # ^ eq. to mteb.get_task("name", splits=[...])

    results = mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    result = results[0]

    assert set(result.hf_subsets) == set(hf_subsets[:1])

    task.hf_subsets = hf_subsets
    results = mteb.evaluate(model, task, cache=cache)
    updated = results[0]

    assert set(updated.hf_subsets) != set(result.hf_subsets)
    assert set(updated.hf_subsets) == set(task.metadata.hf_subsets)

    assert updated.task_name == task.metadata.name, "results should match the task"
    assert updated.get_score() == expected_score, (
        "main score should match the expected value"
    )


def test_resume_keeps_cached_evaluation_phases(tmp_path: Path):
    model = MockSentenceTransformer()
    cache = ResultCache(tmp_path)
    task = MockMultilingualRetrievalTask().filter_eval_splits(["test"])
    first_subset, *other_subsets = task.hf_subsets
    task.hf_subsets = [first_subset]
    first = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]
    task.hf_subsets = [first_subset, *other_subsets]
    resumed = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]

    first_phases = first.evaluation_phases
    assert first_phases
    assert resumed.evaluation_phases[: len(first_phases)] == first_phases
    new_phases = resumed.evaluation_phases[len(first_phases) :]
    assert {phase["subset"] for phase in new_phases} - {""} == set(other_subsets)
    assert min(phase["start"] for phase in new_phases) >= first.evaluation_time


@pytest.mark.parametrize("same_revision", [True, False])
@pytest.mark.parametrize("missing_score", [None, float("nan")], ids=["null", "nan"])
def test_resume_missing_score_checks_dataset_revision(
    tmp_path: Path, same_revision: bool, missing_score: float | None
):
    model = MockSentenceTransformer()
    cache = ResultCache(tmp_path)
    task = MockMultilingualRetrievalTask().filter_eval_splits(["test"])
    original = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]
    path = next(tmp_path.rglob(f"{task.metadata.name}.json"))
    cached = json.loads(path.read_text(encoding="utf-8"))
    if not same_revision:
        cached["dataset_revision"] = "older-revision"
    first, second = cached["scores"]["test"]
    first["main_score"] = missing_score
    second["main_score"] = 0.0
    path.write_text(json.dumps(cached), encoding="utf-8")

    resumed = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]
    scores = {s["hf_subset"]: s["main_score"] for s in resumed.scores["test"]}
    expected = {s["hf_subset"]: s["main_score"] for s in original.scores["test"]}
    if same_revision:
        expected[second["hf_subset"]] = 0.0
    assert scores == expected


def test_evaluate_cached_results_filtered_to_task(tmp_path: Path):
    model = MockSentenceTransformer()
    cache = ResultCache(tmp_path)
    full_task = MockMultilingualRetrievalTask()
    mteb.evaluate(model, full_task, cache=cache, co2_tracker=False)

    task = MockMultilingualRetrievalTask().filter_eval_splits(["test"])
    task.hf_subsets = full_task.hf_subsets[:1]
    result = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]

    assert set(result.eval_splits) == {"test"}
    assert set(result.hf_subsets) == set(task.hf_subsets)


def test_evaluate_merged_results_filtered_to_task(tmp_path: Path):
    model = MockSentenceTransformer()
    cache = ResultCache(tmp_path)
    mteb.evaluate(
        model,
        MockMultilingualRetrievalTask().filter_eval_splits(["val"]),
        cache=cache,
        co2_tracker=False,
    )

    task = MockMultilingualRetrievalTask().filter_eval_splits(["test"])
    result = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0]

    assert set(result.eval_splits) == {"test"}
    # the cache still holds both splits, so the full task loads without rerunning
    full_task = MockMultilingualRetrievalTask().filter_eval_splits(["val", "test"])
    cached = mteb.evaluate(
        model,
        full_task,
        cache=cache,
        overwrite_strategy="only-cache",
        co2_tracker=False,
    )
    assert set(cached[0].eval_splits) == {"val", "test"}


def test_evaluate_reranking_does_not_reuse_cached_retrieval(tmp_path: Path):
    model = mteb.get_model("mteb/baseline-random-encoder")
    cache = ResultCache(tmp_path / "cache")
    retrieval = mteb.evaluate(
        model, MockRetrievalTask(), cache=cache, prediction_folder=tmp_path
    )[0]

    rerank_task = MockRetrievalTask().convert_to_reranking(tmp_path, top_k=1)
    expected = mteb.evaluate(model, rerank_task, cache=None)[0]
    rerank_task = MockRetrievalTask().convert_to_reranking(tmp_path, top_k=1)
    reranked = mteb.evaluate(model, rerank_task, cache=cache)[0]
    assert reranked.get_score() == expected.get_score() != retrieval.get_score()

    retrieval_again = mteb.evaluate(model, MockRetrievalTask(), cache=cache)[0]
    assert retrieval_again.get_score() == retrieval.get_score()


def test_evaluate_reranking_does_not_reuse_other_top_k(tmp_path: Path):
    model = mteb.get_model("mteb/baseline-random-encoder")
    cache = ResultCache(tmp_path / "cache")
    retrieval = mteb.evaluate(
        model, MockRetrievalTask(), cache=None, prediction_folder=tmp_path
    )[0]

    rerank_task = MockRetrievalTask().convert_to_reranking(tmp_path, top_k=1)
    top_1 = mteb.evaluate(model, rerank_task, cache=cache)[0]
    # the corpus has two documents, so this reranks all of it
    rerank_task = MockRetrievalTask().convert_to_reranking(tmp_path, top_k=2)
    top_2 = mteb.evaluate(model, rerank_task, cache=cache)[0]
    assert top_2.get_score() == retrieval.get_score() != top_1.get_score()

    rerank_task = MockRetrievalTask().convert_to_reranking(tmp_path, top_k=2)
    cached = mteb.evaluate(
        model, rerank_task, cache=cache, overwrite_strategy="only-cache"
    )[0]
    assert cached.get_score() == top_2.get_score()


def test_evaluate_aggregate_ignores_extra_cached_subtask_subsets(tmp_path: Path):
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockAggregatedTask()
    cache = ResultCache(tmp_path / "cache")
    mteb.evaluate(model, task.metadata.tasks, cache=cache, co2_tracker=False)
    shutil.copytree(tmp_path / "cache", tmp_path / "clean")
    expected = mteb.evaluate(
        model,
        task,
        cache=ResultCache(tmp_path / "clean"),
        overwrite_strategy="only-cache",
        co2_tracker=False,
    )[0].get_score()

    # a subtask's cache file holds a subset the aggregate does not use
    subtask = task.metadata.tasks[0]
    path = cache.get_task_result_path(
        subtask.metadata.name,
        model.mteb_model_meta.model_name_as_path(),
        model.mteb_model_meta.revision,
    )
    cached = json.loads(path.read_text())
    split = task.eval_splits[0]
    extra = {**cached["scores"][split][0], "hf_subset": "extra", "main_score": 0.0}
    cached["scores"][split].append(extra)
    path.write_text(json.dumps(cached))

    result = mteb.evaluate(
        model, task, cache=cache, overwrite_strategy="only-cache", co2_tracker=False
    )[0]

    assert result.get_score() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "task", "expected_score", "splits"),
    [(*mock_classification, ["train"])],
    ids=["mock_classification"],
)
def test_evaluate_overwrites(
    model: EncoderProtocol,
    task: AbsTask,
    expected_score: float,
    splits: list[str],
    tmp_path: Path,
):
    cache = ResultCache(tmp_path)

    task._eval_splits = splits
    # ^ eq. to mteb.get_task("name", splits=[...])

    # run part of a task to make an incomplete result
    results = mteb.evaluate(model, task, cache=cache, co2_tracker=False)

    task._eval_splits = task.metadata.eval_splits  # reset splits to default

    with pytest.raises(
        ValueError, match="'only-cache' and the results file exists for task"
    ):
        results = mteb.evaluate(
            model, task, cache=cache, overwrite_strategy="only-cache"
        )

    with pytest.raises(
        ValueError, match="'never' and the results file exists for task"
    ):
        results = mteb.evaluate(model, task, cache=cache, overwrite_strategy="never")

    # should just overwrite
    results = mteb.evaluate(model, task, cache=cache, overwrite_strategy="always")
    assert results[0].get_score() == expected_score, (
        "main score should match the expected value"
    )


def test_evaluate_aggregated_task():
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockAggregatedTask()
    mteb.evaluate(model, task, cache=None)


def _aggregate_result_path(model, task: MockAggregatedTask, cache: ResultCache) -> Path:
    return cache.get_task_result_path(
        task.metadata.name,
        model.mteb_model_meta.model_name_as_path(),
        model.mteb_model_meta.revision,
    )


def _evaluate_with_failed_subtask(
    model,
    task: MockAggregatedTask,
    cache: ResultCache,
    monkeypatch: pytest.MonkeyPatch,
    overwrite_strategy: str = "only-missing",
):
    with monkeypatch.context() as patch:
        patch.setattr(
            type(task.metadata.tasks[0]),
            "evaluate",
            Mock(side_effect=RuntimeError("subtask failed")),
        )
        return mteb.evaluate(
            model,
            task,
            cache=cache,
            raise_error=False,
            overwrite_strategy=overwrite_strategy,
            co2_tracker=False,
        )


def test_evaluate_aggregate_does_not_cache_failed_subtask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Without all subtasks the aggregate has no score, so a rerun has to compute it instead of loading None."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockAggregatedTask()
    cache = ResultCache(tmp_path)

    failed = _evaluate_with_failed_subtask(model, task, cache, monkeypatch)
    assert failed.exceptions
    assert not _aggregate_result_path(model, task, cache).exists()

    result = mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    assert not result.exceptions
    assert result[0].scores[task.eval_splits[0]][0]["main_score"] is not None


def test_evaluate_aggregate_failed_subtask_keeps_cached_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failed rerun must not replace a finished aggregate result with None."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockAggregatedTask()
    cache = ResultCache(tmp_path)
    mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    path = _aggregate_result_path(model, task, cache)
    expected = path.read_text()

    _evaluate_with_failed_subtask(
        model, task, cache, monkeypatch, overwrite_strategy="always"
    )

    assert path.read_text() == expected


def test_evaluate_aggregate_recomputes_cached_none_score(tmp_path: Path):
    """Result files already saved with a None score are treated as missing."""
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockAggregatedTask()
    cache = ResultCache(tmp_path)
    expected = mteb.evaluate(model, task, cache=cache, co2_tracker=False)[0].get_score()

    path = _aggregate_result_path(model, task, cache)
    cached = json.loads(path.read_text())
    scores = cached["scores"][task.eval_splits[0]][0]
    scores["main_score"] = None
    scores[task.metadata.main_score] = None
    path.write_text(json.dumps(cached))

    result = mteb.evaluate(model, task, cache=cache, co2_tracker=False)
    assert result[0].get_score() == expected


def test_evaluate_aggregated_task_with_cache(tmp_path: Path):
    """Test evaluating an aggregate task with caching.

    Verifies both that:
    1. If the aggregate file is missing but all sub-tasks are cached, it falls back
       to combining the cached subtask results under ONLY_CACHE strategy.
    2. Once the aggregate file is generated and saved, it can be loaded directly
       on subsequent runs without re-evaluating or calling fallback (verified
       by deleting the individual sub-task cache files prior to the second call).
    """
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockAggregatedTask()
    cache = ResultCache(tmp_path)
    # evaluate tasks individually
    mteb.evaluate(model, task.metadata.tasks, cache=cache)

    path = cache.get_task_result_path(
        task.metadata.name,
        model.mteb_model_meta.model_name_as_path(),
        model.mteb_model_meta.revision,
    )
    assert not path.exists()
    # should be able to load results even if aggregated task results do not exist
    results = mteb.evaluate(model, task, cache=cache, overwrite_strategy="only-cache")
    assert len(results.task_results) == 1
    score1 = results.task_results[0].get_score()
    assert path.exists()

    # Delete individual sub-task cache files to ensure we load from the aggregate file
    for subtask in task.metadata.tasks:
        sub_path = cache.get_task_result_path(
            subtask.metadata.name,
            model.mteb_model_meta.model_name_as_path(),
            model.mteb_model_meta.revision,
        )
        sub_path.unlink()
        assert not sub_path.exists()

    cached_results = mteb.evaluate(
        model, task, cache=cache, overwrite_strategy="only-cache"
    )
    assert len(cached_results.task_results) == 1
    assert cached_results.task_results[0].get_score() == pytest.approx(score1)


def test_run_private_task_warning(caplog: pytest.LogCaptureFixture):
    """Test that a warning is correctly logged in an attempt run a private dataset is made"""
    task = mteb.get_task("Code1Retrieval")
    from mteb.timing import TimingStack

    def load_data_dataset_not_found(
        num_proc: int | None = None,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ):
        raise DatasetNotFoundError

    task.load_data = load_data_dataset_not_found
    model = mteb.get_model("mteb/baseline-random-encoder")

    with caplog.at_level(logging.WARNING):
        result = mteb.evaluate(model, task, cache=None)
        assert len(result.task_results) == 0
        assert "Dataset for private task 'Code1Retrieval' not found" in caplog.text


def test_run_private_task():
    """Tests that private task is run if it is possible to load the data"""
    task = MockRetrievalTask()
    task_metadata = copy(task.metadata)
    task_metadata.is_public = False
    task.metadata = task_metadata
    model = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(model, task, cache=None, public_only=False)
    assert len(results.task_results) == 1


def test_run_task_raise_error():
    """Test that the error is not caught unintentionally"""
    task = MockRetrievalTask()

    def load_error(
        num_proc: int | None = None,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ):
        raise RuntimeError("Test error")

    task.load_data = load_error
    model = mteb.get_model("mteb/baseline-random-encoder")
    with pytest.raises(RuntimeError, match="Test error"):
        mteb.evaluate(model, task, cache=None)


def test_run_list_with_error():
    """Test that errors are correctly suppressed, when specified"""
    error_task = MockRetrievalTask()

    def load_error():
        raise RuntimeError("Test error")

    error_task.load_data = load_error
    task = MockRetrievalTask()

    model = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(model, [error_task, task], cache=None, raise_error=False)
    assert len(results.task_results) == 1
    assert len(results.exceptions) == 1


def test_evaluate_model_meta_load_error():
    """Test that model loading errors are suppressed when raise_error=False"""
    task = MockClassificationTask()

    def failing_loader(*args: Any, **kwargs: Any):
        raise RuntimeError("Failed to download model weights")

    meta = mteb.get_model_meta("mteb/baseline-random-encoder").model_copy(
        update={"loader": failing_loader}
    )

    with pytest.raises(RuntimeError, match="Failed to download model weights"):
        mteb.evaluate(meta, task, cache=None)

    results = mteb.evaluate(meta, task, cache=None, raise_error=False)
    assert len(results.task_results) == 0
    assert len(results.exceptions) == 1
    assert "Failed to download model weights" in str(results.exceptions[0].exception)


def test_evaluate_unloads_data_when_not_preloaded():
    """Test that evaluate() unloads data when it was not preloaded."""
    model = MockSentenceTransformer()
    task = MockClassificationTask()

    assert task.data_loaded is False
    mteb.evaluate(model, task, cache=None, co2_tracker=False)
    assert task.data_loaded is False, "evaluate() should unload data it loaded"


def test_evaluate_preserves_preloaded_data_across_multiple_calls():
    """Test that preloaded data persists across multiple evaluate() calls."""
    model = MockSentenceTransformer()
    task = MockClassificationTask()

    task.load_data()
    assert task.data_loaded is True

    mteb.evaluate(model, task, cache=None, co2_tracker=False)
    _ = task.dataset["test"]  # Verify dataset wasn't unloaded

    mteb.evaluate(model, task, cache=None, co2_tracker=False)
    _ = task.dataset["test"]  # Verify dataset persists across multiple calls


def test_evaluate_experiment(tmp_path: Path):
    """Test that evaluate() can be used in an experiment context."""
    model = mteb.get_model(
        "mteb/baseline-random-encoder", test_param=123, test_param2="abc"
    )
    task = MockClassificationTask()
    cache = ResultCache(tmp_path)

    mteb.evaluate(model, task, cache=cache)

    expected_path = (
        Path("results")
        / model.mteb_model_meta.model_name_as_path()
        / model.mteb_model_meta.revision
        / "experiments"
        / "test_param_123__test_param2_abc"
        / "MockClassificationTask.json"
    )
    assert (tmp_path / expected_path).exists()


def test_evaluate_keeps_torch_dtypes_separate() -> None:
    import torch

    runs = []
    for dtype in (torch.float32, torch.float64):
        model = mteb.get_model(
            "mteb/baseline-random-encoder", array_framework="torch", dtype=dtype
        )
        result = mteb.evaluate(
            model, MockRetrievalTask(), cache=None, co2_tracker=False
        )
        assert result.model_meta is not None
        assert result.model_meta.experiment_kwargs == {
            "array_framework": "torch",
            "dtype": dtype,
        }
        runs.append(result)

    scores = mteb.BenchmarkResults(model_results=runs).to_dataframe(format="long")
    assert set(scores["experiment_id"]) == {
        "array_framework_torch__dtype_torch.float32",
        "array_framework_torch__dtype_torch.float64",
    }


def test_evaluate_keeps_embedding_dimensions_separate() -> None:
    runs = [
        mteb.evaluate(
            mteb.get_model("mteb/baseline-random-encoder", embed_dim=dim),
            MockRetrievalTask(),
            cache=None,
            co2_tracker=False,
        )
        for dim in (None, 10)
    ]
    results = mteb.BenchmarkResults(model_results=runs)
    scores = results.to_dataframe(format="long")

    assert len(scores) == 2
    assert scores.set_index("experiment_id")["score"].to_dict() == {
        "": runs[0][0].get_score(),
        "embed_dim_10": runs[1][0].get_score(),
    }


@pytest.mark.parametrize("embed_dim", [None, 10])
def test_evaluate_mrl(tmp_path: Path, embed_dim):
    """Test that evaluate() can be used in an experiment context."""
    model = mteb.get_model(
        "mteb/baseline-random-encoder",
        embed_dim=embed_dim,
    )
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path)
    mteb.evaluate(model, task, cache=cache)

    model_meta_path = (
        tmp_path
        / "results"
        / model.mteb_model_meta.model_name_as_path()
        / model.mteb_model_meta.revision
    )
    if embed_dim is not None:
        model_meta_path = model_meta_path / "experiments" / "embed_dim_10"
    model_meta_path = model_meta_path / "model_meta.json"  # noqa: PLR6104
    with model_meta_path.open(encoding="utf-8") as f:
        model_meta_json = json.load(f)
    model_meta_json["loader"] = None  # otherwise meta won't be validated
    model_meta = ModelMeta.model_validate(model_meta_json)
    assert isinstance(model_meta.embed_dim, int)


def test_mrl_unsupported_dim():
    """Test that passing unsupported mrl dim raises an error."""
    # try to load model with mrl, but wrong dim
    with pytest.raises(
        ValueError, match="is not in the model's supported embedding dimensions"
    ):
        mteb.get_model(
            "mteb/baseline-random-encoder",
            embed_dim=100,
        )

    # try to load model that don't support mrl
    with pytest.raises(
        ValueError, match="does not match the model's embedding dimension"
    ):
        mteb.get_model(
            "intfloat/multilingual-e5-small",
            embed_dim=100,
        )


def test_precision_arg(tmp_path: Path):
    """A ``precision`` encode kwarg is recorded as ``output_dtypes`` before the cache
    lookup, so precision-specific runs live in their own experiment namespace and do
    not reuse (or overwrite) the default cached result.

    Regression test for https://github.com/embeddings-benchmark/mteb/issues/5394
    """
    model = SentenceTransformerEncoderWrapper(MockSentenceTransformer())
    task = MockClassificationTask()
    cache = ResultCache(tmp_path)

    result = mteb.evaluate(
        model,
        task,
        cache=cache,
        encode_kwargs={"precision": "int8"},
        prediction_folder=tmp_path / "predictions",
    )
    assert result.experiment_name == "output_dtypes_int8"
    assert result.model_meta is not None
    assert result.model_meta.experiment_kwargs == {"output_dtypes": "int8"}

    default_path = (
        tmp_path
        / "results"
        / model.mteb_model_meta.model_name_as_path()
        / model.mteb_model_meta.revision
        / f"{task.metadata.name}.json"
    )
    experiment_path = (
        default_path.parent / "experiments" / "output_dtypes_int8" / default_path.name
    )
    assert not default_path.exists()
    assert experiment_path.exists()

    prediction_path = (
        tmp_path
        / "predictions"
        / experiment_path.parent.relative_to(tmp_path / "results")
        / task.prediction_file_name
    )
    predictions = json.loads(prediction_path.read_text())
    assert predictions["mteb_model_meta"]["experiment_name"] == result.experiment_name

    saved_meta = json.loads(
        (experiment_path.parent / "model_meta.json").read_text(encoding="utf-8")
    )
    assert saved_meta["experiment_kwargs"]["output_dtypes"] == OutputDType.INT8

    # a later default evaluation must not reuse the quantized result
    mteb.evaluate(model, task, cache=cache)
    assert default_path.exists()


def test_encode_kwargs_recorded_as_experiment():
    meta = mteb.get_model_meta("mteb/baseline-random-encoder")
    assert meta._with_encode_kwargs({"batch_size": 8}) is meta
    experiment_meta = meta._with_encode_kwargs({"batch_size": 8, "truncate_dim": 4})
    assert experiment_meta.experiment_kwargs == {"truncate_dim": 4}


@pytest.mark.parametrize(
    "task",
    MOCK_TASK_TEST_GRID_MONOLINGUAL,
    ids=lambda x: x.metadata.name,
)
def test_num_proc_reaches_every_dataloader(task: AbsTask) -> None:
    class _NumWorkersRecordingBaseline(RandomEncoderBaseline):
        """Random baseline that records the num_workers of every dataloader it encodes."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.num_workers: list[int] = []
            self.mteb_model_meta = ModelMeta.create_empty(
                overwrites=dict(
                    similarity_fn_name=ScoringFunction.COSINE,
                    modalities=["image", "text"],
                )
            )

        def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any) -> Array:
            self.num_workers.append(inputs.num_workers)
            inputs.num_workers = 0  # only record the request, iterate in-process
            return super().encode(inputs, **kwargs)

    model = _NumWorkersRecordingBaseline("test_model", revision=None)
    mteb.evaluate(model, task, cache=None, num_proc=2)

    assert model.num_workers
    assert all(n == 2 for n in model.num_workers)


@pytest.mark.parametrize("task", MOCK_MAEB_TASK_GRID)
def test_mock_maeb_tasks(task: AbsTask):
    pytest.importorskip("torchaudio", reason="Audio dependencies are not installed")
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, cache=None)


@pytest.mark.parametrize("task", MOCK_MVEB_TASK_GRID)
def test_mock_mveb_tasks(task: AbsTask):
    pytest.importorskip("torchcodec", reason="Audio dependencies are not installed")
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, cache=None)


@pytest.mark.parametrize("task", MOCK_MULTIMODAL_TASKS, ids=lambda x: x.metadata.name)
def test_mock_mmeb_tasks(task: AbsTask):
    pytest.importorskip("torchcodec", reason="Audio dependencies are not installed")
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, cache=None)


class MockCrashTask(MockMultilingualClassificationTask):
    def _evaluate_subset(self, model, data_split, hf_split, hf_subset, **kwargs: Any):
        if hf_subset == "fra":
            raise RuntimeError("Crash on fra")
        return {"accuracy": 0.8}


def test_evaluate_intermediate_cache_on_crash(tmp_path: Path):
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = MockCrashTask()
    cache = ResultCache(tmp_path)

    with pytest.raises(RuntimeError, match="Crash on fra"):
        mteb.evaluate(model, task, cache=cache, co2_tracker=False)

    cached_result = cache.load_task_result(task.metadata.name, model.mteb_model_meta)
    assert cached_result is not None
    assert "test" in cached_result.scores
    scores = cached_result.scores["test"]
    assert len(scores) == 1
    assert scores[0]["hf_subset"] == "eng"
    assert scores[0]["main_score"] == 0.8


def test_task_result_from_task_results_merging():
    task = MockClassificationTask()
    scores = {
        "test": {
            "subset1": {
                "main_score": 0.8,
                "accuracy": 0.8,
                "mteb_version": "1.0.0",
            },
            "subset2": {
                "main_score": 0.9,
                "accuracy": 0.9,
            },
        }
    }

    current_version = mteb.__version__
    result = TaskResult.from_task_results(
        task=task,
        scores=scores,
        evaluation_time=12.5,
        kg_co2_emissions=0.07,
    )

    assert result.kg_co2_emissions == 0.07
    assert result.evaluation_time == 12.5
    assert len(result.scores["test"]) == 2

    subset1_score = next(
        s for s in result.scores["test"] if s["hf_subset"] == "subset1"
    )
    subset2_score = next(
        s for s in result.scores["test"] if s["hf_subset"] == "subset2"
    )

    assert subset1_score["accuracy"] == 0.8
    assert subset2_score["accuracy"] == 0.9
    assert subset1_score["mteb_version"] == "1.0.0"
    assert subset2_score["mteb_version"] == current_version

    if current_version == "1.0.0":
        assert result.mteb_version == "1.0.0"
    else:
        assert result.mteb_version == f"1.0.0-{current_version}"
