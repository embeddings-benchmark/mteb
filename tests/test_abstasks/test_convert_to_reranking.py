import json
from pathlib import Path

import pytest

import mteb
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import MockRetrievalTask


def test_two_stage_reranking(tmp_path: Path):
    de = mteb.get_model("mteb/baseline-random-encoder")
    ce = mteb.get_model("mteb/baseline-random-cross-encoder")
    task = MockRetrievalTask()
    cache = ResultCache(tmp_path)
    results_folder = tmp_path / "retrieve_results" / "de"
    de_results = mteb.evaluate(
        de,
        task,
        overwrite_strategy="always",
        prediction_folder=results_folder,
        cache=cache,
    )
    task = task.convert_to_reranking(results_folder, top_k=1)
    assert len(task.dataset["default"]["test"]["top_ranked"]["q1"]) == 1

    ce_results = mteb.evaluate(
        ce,
        task,
        overwrite_strategy="always",
        cache=cache,
    )

    assert (
        de_results[0].scores["test"][0]["ndcg_at_1"]
        == ce_results[0].scores["test"][0]["ndcg_at_1"]
    )


@pytest.mark.parametrize(
    ("ignore_identical_ids", "skip_first_result", "expected"),
    [
        (False, False, ["q1"]),
        (True, False, ["d1"]),
        (False, True, ["q1", "d1"]),
        (True, True, ["d1", "d2"]),
    ],
)
def test_convert_to_reranking_candidates(
    tmp_path: Path,
    ignore_identical_ids: bool,
    skip_first_result: bool,
    expected: list[str],
):
    task = MockRetrievalTask()
    task.ignore_identical_ids = ignore_identical_ids
    task.skip_first_result = skip_first_result
    task.load_data()
    scores = {"q1": {"q1": 1.0, "d1": 0.9, "d2": 0.1}}
    previous_results = {"mteb_model_meta": {}}
    for subset, splits in task.dataset.items():
        previous_results[subset] = dict.fromkeys(splits, scores)
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(previous_results))

    task = task.convert_to_reranking(predictions, top_k=1)

    assert task.dataset["default"]["test"]["top_ranked"]["q1"] == expected


def test_convert_to_reranking_breaks_ties_by_descending_doc_id(tmp_path: Path):
    scores = {
        "q1": {"d1": 0.5, "d2": 0.5},
        "q2": {"d2": 0.5, "d1": 0.5},
    }
    previous_results = {
        "mteb_model_meta": {},
        "default": {"test": scores, "val": scores},
    }
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(previous_results))

    task = MockRetrievalTask().convert_to_reranking(predictions, top_k=1)

    assert task.dataset["default"]["test"]["top_ranked"] == {"q1": ["d2"], "q2": ["d2"]}
