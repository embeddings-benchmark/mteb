from __future__ import annotations

import numpy as np
from sklearn.metrics import v_measure_score

from mteb._evaluators import ClusteringEvaluator
from mteb.timing import TimingStack


class TestClusteringEvaluator:
    def test_clustering_v_measure(self):
        labels = [1, 2, 3]

        clusterer = ClusteringEvaluator(hf_subset="", hf_split="", timer=TimingStack())
        result = clusterer(np.eye(len(labels)), labels)

        assert v_measure_score(labels, result) == 1.0
