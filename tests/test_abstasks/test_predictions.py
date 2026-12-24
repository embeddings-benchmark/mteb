import json
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict
from sklearn.metrics import v_measure_score

import mteb
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import (
    MockBitextMiningTask,
    MockClassificationTask,
    MockImageTextPairClassificationTask,
    MockMultilingualParallelBitextMiningTask,
    MockPairClassificationTask,
    MockRegressionTask,
    MockRetrievalTask,
    MockSTSTask,
    MockTextZeroShotClassificationTask,
)
from mteb.mocks.mock_tasks.clustering import MockClusteringTask


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        (
            MockBitextMiningTask(),
            {
                "sentence1-sentence2": [
                    pytest.approx({"corpus_id": 0, "score": 0.7375020384788513}),
                    pytest.approx({"corpus_id": 1, "score": 0.7731509208679199}),
                ]
            },
        ),
        (
            MockClassificationTask(),
            [
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [0, 1],
            ],
        ),
        (
            MockTextZeroShotClassificationTask(),
            {
                "0": {
                    "0": pytest.approx(1.0),
                    "1": pytest.approx(0.684063732624054),
                },
                "1": {
                    "0": pytest.approx(0.684063732624054),
                    "1": pytest.approx(1.0),
                },
            },
        ),
        (
            MockRetrievalTask(),
            {
                "q1": {
                    "d2": pytest.approx(0.7302242517471313),
                    "d1": pytest.approx(0.7787374258041382),
                },
                "q2": {
                    "d2": pytest.approx(0.7675943970680237),
                    "d1": pytest.approx(0.7900890707969666),
                },
            },
        ),
        (
            MockSTSTask(),
            pytest.approx(
                {
                    "cosine_scores": pytest.approx(
                        [0.7375020980834961, 0.7731508016586304]
                    ),
                    "euclidean_distances": pytest.approx(
                        [-2.4108424186706543, -2.1905980110168457]
                    ),
                    "manhattan_distances": pytest.approx(
                        [-11.177837371826172, -10.721406936645508]
                    ),
                    "similarity_scores": pytest.approx(
                        [0.7375020384788513, 0.7731509208679199]
                    ),
                }
            ),
        ),
        (
            MockPairClassificationTask(),
            {
                "cosine_scores": pytest.approx(
                    [0.7375020980834961, 0.7731508016586304]
                ),
                "dot_scores": pytest.approx([7.974165916442871, 8.176445960998535]),
                "euclidean_distances": pytest.approx(
                    [2.4108424186706543, 2.1905980110168457]
                ),
                "manhattan_distances": pytest.approx(
                    [11.177837371826172, 10.721406936645508]
                ),
                "similarity_scores": pytest.approx(
                    [0.7375020384788513, 0.7731509208679199]
                ),
            },
        ),
        (MockClusteringTask(), [[0, 1, 2]]),
        # TODO: #3441
        # Disabled due to being too flaky.
        # (
        #     LegacyMockClusteringFastTask(seed=1),
        #     {"Level 0": [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 2, 1]]},
        # ),
        (
            MockRegressionTask(),
            [pytest.approx([1.0000001192092896, 0.33665788173675537])] * 10,
        ),
        (
            MockImageTextPairClassificationTask(),
            [
                [pytest.approx([0.7708745002746582])],
                [pytest.approx([0.7533516883850098])],
            ],
        ),
    ],
)
def test_predictions(tmp_path: Path, task, expected):
    """Run evaluation for each mock task and check predictions."""
    if "image" in task.metadata.modalities:
        pytest.importorskip(
            "torchvision", reason="torchvision is required for image tasks"
        )
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, prediction_folder=tmp_path, cache=None)

    with task._predictions_path(tmp_path).open(encoding="utf-8") as f:
        full_predictions = json.load(f)

    predictions = full_predictions["default"]["test"]
    if isinstance(task, MockClusteringTask):
        # KMeans cluster-id assignment is not stable across sklearn versions;
        # compare permutation-invariantly against the ground truth.
        assert v_measure_score(expected[0], predictions[0]) == 1.0
    else:
        assert predictions == expected


def test_clustering_predictions_keep_skipped_cluster_sets(tmp_path: Path) -> None:
    """A cluster set with a single label is not clustered, but still has a row in the predictions."""
    task = MockClusteringTask()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "sentences": [
                        ["This is a test sentence", "This is another test sentence"],
                        [
                            "This is a test sentence",
                            "This is another test sentence",
                            "This is a third test sentence",
                        ],
                    ],
                    "labels": [[0, 0], [0, 1, 2]],
                }
            )
        }
    )
    task.data_loaded = True
    model = mteb.get_model_meta("mteb/baseline-random-encoder")
    mteb.evaluate(model, task, prediction_folder=tmp_path, cache=None)

    with task._predictions_path(tmp_path).open(encoding="utf-8") as f:
        predictions = json.load(f)["default"]["test"]

    assert len(predictions) == 2
    assert predictions[0] == [0, 0]
    assert v_measure_score([0, 1, 2], predictions[1]) == 1.0


def test_parallel_bitext_predictions_keep_cached_pairs(tmp_path: Path) -> None:
    model = mteb.get_model("mteb/baseline-random-encoder")
    pairs = MockMultilingualParallelBitextMiningTask.metadata.hf_subsets
    for hf_subsets in (pairs[:1], pairs):
        task = MockMultilingualParallelBitextMiningTask().filter_languages(
            None, hf_subsets=hf_subsets
        )
        mteb.evaluate(
            model,
            task,
            cache=ResultCache(tmp_path / "cache"),
            prediction_folder=tmp_path / "predictions",
        )

    path = task._predictions_path(tmp_path / "predictions")
    predictions = json.loads(path.read_text(encoding="utf-8"))
    assert predictions["parallel"]["test"].keys() == set(pairs)


def test_predictions_separate_runs(tmp_path: Path) -> None:
    task = MockRetrievalTask()
    models = [
        mteb.get_model("mteb/baseline-random-encoder"),
        mteb.get_model("mteb/baseline-random-sparse-encoder"),
    ]
    for model in models:
        mteb.evaluate(model, task, prediction_folder=tmp_path, cache=None)

    with pytest.raises(ValueError, match="Multiple predictions"):
        task.convert_to_reranking(tmp_path)

    for model in models:
        meta = model.mteb_model_meta
        path = (
            tmp_path
            / meta.model_name_as_path()
            / str(meta.revision)
            / task.prediction_file_name
        )
        predictions = json.loads(path.read_text())
        assert predictions["mteb_model_meta"]["model_name"] == meta.name
        assert {"test", "val"} <= predictions["default"].keys()
        task = MockRetrievalTask().convert_to_reranking(path)
        assert task._previous_results_model_meta == {
            **predictions["mteb_model_meta"],
            "top_k": 10,
        }
