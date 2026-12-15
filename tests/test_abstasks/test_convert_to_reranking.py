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
    ("ignore_identical_ids", "expected"), [(True, ["d1"]), (False, ["q1"])]
)
def test_convert_to_reranking_query_own_id(
    tmp_path: Path, ignore_identical_ids: bool, expected: list[str]
):
    # scoring drops a query's own id when ignore_identical_ids is set,
    # so then it must not take one of the top_k slots
    task = MockRetrievalTask()
    task.ignore_identical_ids = ignore_identical_ids
    task.load_data()
    scores = {"q1": {"q1": 1.0, "d1": 0.9, "d2": 0.1}}
    previous_results = {"mteb_model_meta": {}}
    for subset, splits in task.dataset.items():
        previous_results[subset] = dict.fromkeys(splits, scores)
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(previous_results))

    task = task.convert_to_reranking(predictions, top_k=1)

    assert task.dataset["default"]["test"]["top_ranked"]["q1"] == expected
