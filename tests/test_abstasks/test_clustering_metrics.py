from __future__ import annotations

import random

import numpy as np

import mteb
from mteb.abstasks.clustering import _evaluate_clustering_bootstrapped
from mteb.get_tasks import _TASKS_REGISTRY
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


def test_documents_without_a_label_at_a_level_are_left_out_of_that_level():
    # the last two documents stop at level 0, so level 1 only has the a/b
    # documents, which k-means separates perfectly
    embeddings = np.array([[0.0], [0.0], [10.0], [10.0], [0.0], [0.0]])
    labels = [["x", "a"], ["x", "a"], ["x", "b"], ["x", "b"], ["x"], ["x"]]
    scores, _ = _evaluate_clustering_bootstrapped(
        embeddings,
        labels,
        n_clusters=1,
        cluster_size=4,
        kmean_batch_size=6,
        max_depth=None,
        rng_state=random.Random(0),
        seed=0,
    )

    assert scores["v_measure"]["Level 1"] == [1.0]
    assert scores["ami"]["Level 1"] == [1.0]


def test_count_missing_levels_as_class_keeps_the_old_scoring():
    # the last two documents stop at level 0, the old scoring keeps them at level 1
    # as a third class, which k-means can't tell apart from the a documents
    embeddings = np.array([[0.0], [0.0], [10.0], [10.0], [0.0], [0.0]])
    labels = [["x", "a"], ["x", "a"], ["x", "b"], ["x", "b"], ["x"], ["x"]]
    scores, assignments = _evaluate_clustering_bootstrapped(
        embeddings,
        labels,
        n_clusters=1,
        cluster_size=6,
        kmean_batch_size=6,
        max_depth=None,
        rng_state=random.Random(0),
        seed=0,
        cluster_all_documents=True,
        count_missing_levels_as_class=True,
    )

    assert len(assignments["Level 1"][0]) == len(labels)
    assert scores["v_measure"]["Level 1"][0] < 1.0


def test_only_historic_tasks_count_missing_levels_as_class():
    # Do NOT add new tasks to this list, they should use the default scoring.
    historic_tasks = {
        "ArXivHierarchicalClusteringP2P",
        "ArXivHierarchicalClusteringS2S",
        "SNLHierarchicalClusteringP2P",
        "SNLHierarchicalClusteringS2S",
        "VGHierarchicalClusteringP2P",
        "VGHierarchicalClusteringS2S",
    }
    tasks = {
        name
        for name, task in _TASKS_REGISTRY.items()
        if getattr(task, "count_missing_levels_as_class", False)
    }
    assert tasks == historic_tasks
