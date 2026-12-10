from __future__ import annotations

from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict
from sklearn.metrics import v_measure_score
from torch.utils.data import DataLoader

from mteb._evaluators import ClusteringEvaluator
from mteb.mocks.mock_tasks.clustering import MockClusteringTask
from mteb.models.abs_encoder import AbsEncoder
from mteb.timing import TimingStack


class TestClusteringEvaluator:
    def test_clustering_v_measure(self):
        labels = [1, 2, 3]

        clusterer = ClusteringEvaluator(hf_subset="", hf_split="", timer=TimingStack())
        result = clusterer(np.eye(len(labels)), labels)

        assert v_measure_score(labels, result) == 1.0
