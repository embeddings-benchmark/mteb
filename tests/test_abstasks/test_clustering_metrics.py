from __future__ import annotations

import itertools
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


def _hierarchical_dataset():
    # two levels on every document, so the test does not depend on how documents
    # without a label at a level are handled
    embeddings, labels = _well_separated_dataset(
        n_clusters=3, points_per_cluster=12, seed=2
    )
    labels = [[label[0], f"{label[0]}-sub"] for label in labels]
    return embeddings, labels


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


def test_without_bootstrap_each_level_is_clustered_once_on_all_documents():
    embeddings, labels = _hierarchical_dataset()
    scores, assignments = _run_bootstrapped(embeddings, labels, bootstrap=False)

    # n_clusters and cluster_size are not used: one experiment over every document
    n_documents_per_level = {"Level 0": 36, "Level 1": 36}
    for level, n_documents in n_documents_per_level.items():
        assert len(assignments[level]) == 1
        assert len(assignments[level][0]) == n_documents
        for metric_scores in scores.values():
            assert len(metric_scores[level]) == 1

    # the assignment follows the order of the documents: well separated clusters
    # are recovered exactly, so the partition equals the label partition
    for level, i_level in (("Level 0", 0), ("Level 1", 1)):
        (assignment,) = assignments[level]
        level_labels = [label[i_level] for label in labels]
        assert len(set(assignment)) == len(set(level_labels))
        for (a, label_a), (b, label_b) in itertools.combinations(
            zip(assignment, level_labels, strict=True), 2
        ):
            assert (a == b) == (label_a == label_b)
        assert scores["v_measure"][level][0] == pytest.approx(1.0)
        assert scores["ami"][level][0] == pytest.approx(1.0)


def test_without_bootstrap_two_runs_give_identical_results():
    embeddings, labels = _hierarchical_dataset()
    # the random state and the number of experiments play no part without bootstrap
    first = _run_bootstrapped(
        embeddings, labels, bootstrap=False, rng_state=random.Random(1), n_clusters=2
    )
    second = _run_bootstrapped(
        embeddings, labels, bootstrap=False, rng_state=random.Random(2), n_clusters=9
    )
    assert first == second


def test_bootstrap_is_on_by_default():
    embeddings, labels = _hierarchical_dataset()
    default = _run_bootstrapped(embeddings, labels)
    explicit = _run_bootstrapped(embeddings, labels, bootstrap=True)
    assert default == explicit
    scores, assignments = default
    assert len(scores["v_measure"]["Level 0"]) == 4
    assert [len(assignment) for assignment in assignments["Level 0"]] == [7] * 4


def test_default_draws_indices_with_replacement_from_the_random_state(monkeypatch):
    # the default call keeps drawing `n_clusters` index lists of `cluster_size` through
    # `rng_state.choices`. The first coordinate of each document is its index, so the
    # rows passed to `MiniBatchKMeans.fit_predict` hold the drawn indices.
    n_documents = 10
    embeddings = np.zeros((n_documents, 3))
    embeddings[:, 0] = np.arange(n_documents)
    embeddings[:, 1] = np.arange(n_documents) % 2
    labels = [[str(i % 2)] for i in range(n_documents)]

    fitted_indices: list[list[int]] = []
    fit_predict = MiniBatchKMeans.fit_predict

    def recording_fit_predict(self, X, *args: Any, **kwargs: Any):
        fitted_indices.append(np.asarray(X)[:, 0].astype(int).tolist())
        return fit_predict(self, X, *args, **kwargs)

    monkeypatch.setattr(MiniBatchKMeans, "fit_predict", recording_fit_predict)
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

    # recorded on the code before the `bootstrap` option was added
    assert fitted_indices == [
        [8, 7, 4, 2, 5, 4],
        [7, 3, 4, 5, 9, 5],
        [2, 7, 6, 2, 9, 9],
    ]
    # `random.Random.choices` repeats indices, so the default has duplicates
    assert any(len(set(indices)) < len(indices) for indices in fitted_indices)


def test_task_without_bootstrap_scores_each_level_once():
    task = LegacyMockClusteringFastTask()
    assert task.bootstrap is True
    default = mteb.evaluate(
        MockSentenceTransformer(), task, cache=None, co2_tracker=False
    )[0].scores["test"][0]
    assert len(default["v_measures"]["Level 0"]) == task.n_clusters

    task = LegacyMockClusteringFastTask()
    task.bootstrap = False
    scores = mteb.evaluate(
        MockSentenceTransformer(), task, cache=None, co2_tracker=False
    )[0].scores["test"][0]
    assert scores.keys() == default.keys()
    assert len(scores["v_measures"]["Level 0"]) == 1
    assert len(scores["ami_scores"]["Level 0"]) == 1
