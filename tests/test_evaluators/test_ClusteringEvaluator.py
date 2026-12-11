from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import v_measure_score

from mteb._evaluators import ClusteringEvaluator
from mteb.timing import TimingStack


class TestClusteringEvaluator:
    def test_clustering_v_measure(self):
        rng = np.random.default_rng(0)
        centers = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        labels = rng.choice([3, 7, 11], size=90).tolist()
        center_idx = {3: 0, 7: 1, 11: 2}
        embeddings = np.stack([centers[center_idx[l]] for l in labels])
        embeddings += rng.normal(scale=6.0, size=embeddings.shape)

        timer = TimingStack()
        clusterer = ClusteringEvaluator(hf_subset="", hf_split="", timer=timer)
        result = clusterer(embeddings, labels, progress="2/5")

        assert len(result) == len(labels)
        assert len(set(result)) == 3
        assert v_measure_score(labels, result) == pytest.approx(0.40358, abs=1e-5)
        assert [p["name"] for p in timer.phases] == ["Scoring 2/5"]
        assert clusterer(embeddings, labels) == result
