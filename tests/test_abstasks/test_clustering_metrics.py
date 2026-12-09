from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest
from sklearn.cluster import MiniBatchKMeans

import mteb
from mteb.abstasks.clustering import _evaluate_clustering_bootstrapped
from mteb.mocks.mock_tasks import LegacyMockClusteringFastTask
from tests.mock_models import MockSentenceTransformer


def _well_separated_dataset(
    n_clusters: int = 3, points_per_cluster: int = 12, dim: int = 8, seed: int = 0
):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=10.0, size=(n_clusters, dim))
    embeddings = []
    labels: list[list[str]] = []
    for cluster_idx, center in enumerate(centers):
        for _ in range(points_per_cluster):
            embeddings.append(center + rng.normal(scale=0.01, size=dim))
            labels.append([str(cluster_idx)])
    return np.asarray(embeddings), labels


def test_random_labels_ami_near_zero():
    # AMI corrects for chance, so random labels vs k-means partition should
    # score near 0; v_measure does not have this guarantee.
    embeddings, _ = _well_separated_dataset(n_clusters=5, points_per_cluster=40, seed=1)
    rng = random.Random(1)
    labels = [[str(rng.randrange(5))] for _ in range(len(embeddings))]
    scores, _ = _evaluate_clustering_bootstrapped(
        embeddings,
        labels,
        n_clusters=4,
        cluster_size=len(embeddings),
        kmean_batch_size=64,
        max_depth=None,
        rng_state=random.Random(0),
        seed=0,
    )

    mean_ami = float(np.mean(scores["ami"]["Level 0"]))
    assert abs(mean_ami) < 0.1


def test_end_to_end_result_dict_contains_both_metrics():
    results = mteb.evaluate(
        MockSentenceTransformer(),
        LegacyMockClusteringFastTask(),
        cache=None,
        co2_tracker=False,
    )

    scores = results[0].scores["test"][0]
    expected_keys = {
        "v_measure",
        "v_measure_std",
        "v_measures",
        "ami",
        "ami_std",
        "ami_scores",
    }
    assert expected_keys.issubset(scores.keys())
    assert isinstance(scores["v_measure"], float)
    assert isinstance(scores["ami"], float)
    assert isinstance(scores["v_measures"], dict)
    assert isinstance(scores["ami_scores"], dict)


def test_evaluating_twice_gives_the_same_scores():
    # documents and bootstrap samples are drawn per subset, so nothing carries over
    # from one evaluation of the same task object to the next
    task = LegacyMockClusteringFastTask()
    first, second = (
        mteb.evaluate(MockSentenceTransformer(), task, cache=None, co2_tracker=False)[0]
        for _ in range(2)
    )
    assert first.scores == second.scores


def _two_level_dataset():
    # integer labels, since string labels with a missing level are not filtered on main
    # (#6113): 36 documents at level 0, 24 of them at level 1, which repeats the
    # partition of level 0 under other label values
    embeddings, labels = _well_separated_dataset(
        n_clusters=3, points_per_cluster=12, seed=2
    )
    two_levels = [
        [int(label[0]), 10 + int(label[0])] if i % 3 != 0 else [int(label[0])]
        for i, label in enumerate(labels)
    ]
    return embeddings, two_levels


def _run_bootstrapped(embeddings, labels, **kwargs: Any):
    params = {
        "n_clusters": 4,
        "cluster_size": 7,
        "kmean_batch_size": 64,
        "max_depth": None,
        "rng_state": random.Random(0),
        "seed": 0,
    }
    return _evaluate_clustering_bootstrapped(embeddings, labels, **{**params, **kwargs})


def _record_fit_predict(monkeypatch) -> list[dict[str, Any]]:
    # records what each `MiniBatchKMeans.fit_predict` call receives and calls the real method
    calls: list[dict[str, Any]] = []
    fit_predict = MiniBatchKMeans.fit_predict

    def recording_fit_predict(self, X, *args: Any, **kwargs: Any):
        calls.append({"X": np.asarray(X).copy(), "random_state": self.random_state})
        return fit_predict(self, X, *args, **kwargs)

    monkeypatch.setattr(MiniBatchKMeans, "fit_predict", recording_fit_predict)
    return calls


def test_default_draws_indices_with_replacement_from_the_random_state(monkeypatch):
    # the default call keeps drawing `n_clusters` index lists of `cluster_size` through
    # `rng_state.choices`. The first coordinate of each document is its index, so the
    # rows passed to `MiniBatchKMeans.fit_predict` hold the drawn indices.
    n_documents = 10
    embeddings = np.zeros((n_documents, 3))
    embeddings[:, 0] = np.arange(n_documents)
    embeddings[:, 1] = np.arange(n_documents) % 2
    labels = [[str(i % 2)] for i in range(n_documents)]

    calls = _record_fit_predict(monkeypatch)
    _evaluate_clustering_bootstrapped(
        embeddings,
        labels,
        n_clusters=3,
        cluster_size=6,
        kmean_batch_size=64,
        max_depth=None,
        rng_state=random.Random(0),
        seed=0,
    )

    # recorded on main before the `cluster_all_documents` option was added
    assert [call["X"][:, 0].astype(int).tolist() for call in calls] == [
        [8, 7, 4, 2, 5, 4],
        [7, 3, 4, 5, 9, 5],
        [2, 7, 6, 2, 9, 9],
    ]
    # one k-means seed for every experiment of the level
    assert [call["random_state"] for call in calls] == [0, 0, 0]


def test_without_resampling_each_experiment_clusters_all_labelled_documents(
    monkeypatch,
):
    embeddings, labels = _two_level_dataset()
    calls = _record_fit_predict(monkeypatch)
    rng_state = random.Random(0)
    rng_before = rng_state.getstate()
    scores, assignments = _run_bootstrapped(
        embeddings,
        labels,
        cluster_all_documents=True,
        n_clusters=4,
        seed=5,
        rng_state=rng_state,
    )

    # the random state is not drawn from, so `cluster_size` plays no part
    assert rng_state.getstate() == rng_before

    labelled = {
        "Level 0": [i for i, label in enumerate(labels) if len(label) > 0],
        "Level 1": [i for i, label in enumerate(labels) if len(label) > 1],
    }
    assert [len(indices) for indices in labelled.values()] == [36, 24]
    for i_level, (level, indices) in enumerate(labelled.items()):
        assert len(assignments[level]) == 4
        assert [len(assignment) for assignment in assignments[level]] == [
            len(indices)
        ] * 4
        for metric_scores in scores.values():
            assert len(metric_scores[level]) == 4

        # each experiment fits the labelled documents of the level, in their order,
        # with the k-means seeds seed, seed + 1, ...
        level_calls = calls[4 * i_level : 4 * (i_level + 1)]
        assert [call["random_state"] for call in level_calls] == [5, 6, 7, 8]
        for call in level_calls:
            np.testing.assert_array_equal(call["X"], embeddings[indices])
    assert len(calls) == 8

    # well separated clusters are recovered by every seed
    for level in labelled:
        assert scores["ami"][level] == pytest.approx([1.0] * 4)


def _random_dataset():
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(48, 16))
    labels = [[str(label)] for label in rng.integers(0, 8, size=48)]
    assert len({label[0] for label in labels}) == 8
    return embeddings, labels


def test_ami_keeps_its_chance_correction_only_without_resampling():
    # random embeddings and random labels: AMI is near 0 on the 48 documents, while
    # 16,384 draws with replacement from them repeat each document about 340 times
    embeddings, labels = _random_dataset()
    params = {"n_clusters": 10, "cluster_size": 16_384, "kmean_batch_size": 512}

    with_draws, _ = _run_bootstrapped(embeddings, labels, **params)
    without_draws, _ = _run_bootstrapped(
        embeddings, labels, cluster_all_documents=True, **params
    )

    # observed with numpy seeds 0 to 5: means of 0.25 to 0.32 with draws and of
    # -0.016 to 0.037 without
    assert float(np.mean(with_draws["ami"]["Level 0"])) > 0.15
    assert abs(float(np.mean(without_draws["ami"]["Level 0"]))) < 0.08


def test_task_without_resampling_scores_each_experiment_on_all_documents(monkeypatch):
    task = LegacyMockClusteringFastTask()
    assert task.cluster_all_documents is False
    default = mteb.evaluate(
        MockSentenceTransformer(), task, cache=None, co2_tracker=False
    )[0].scores["test"][0]
    assert len(default["v_measures"]["Level 0"]) == task.n_clusters

    task = LegacyMockClusteringFastTask()
    task.cluster_all_documents = True
    calls = _record_fit_predict(monkeypatch)
    scores = mteb.evaluate(
        MockSentenceTransformer(), task, cache=None, co2_tracker=False
    )[0].scores["test"][0]
    assert scores.keys() == default.keys()
    assert len(scores["v_measures"]["Level 0"]) == task.n_clusters
    assert len(scores["ami_scores"]["Level 0"]) == task.n_clusters
    # the task passes `cluster_all_documents` on: each experiment fits the 20
    # embedded documents, with the k-means seeds task.seed, task.seed + 1, ...
    assert [len(call["X"]) for call in calls] == [20] * task.n_clusters
    assert [call["random_state"] for call in calls] == [
        task.seed + i for i in range(task.n_clusters)
    ]


def test_human_concepts_v2_is_scored_without_resampling():
    task = mteb.get_task("HumanConceptsClustering.v2")
    assert task.cluster_all_documents is True
    assert task.metadata.adapted_from == ["HumanConceptsClustering"]
    v1 = mteb.get_task("HumanConceptsClustering")
    assert v1.cluster_all_documents is False
    assert v1.metadata.superseded_by == "HumanConceptsClustering.v2"
