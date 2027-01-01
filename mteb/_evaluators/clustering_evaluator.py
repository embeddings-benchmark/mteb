from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from sklearn import cluster

from mteb.similarity_functions import _to_numpy_compatible

from .evaluator import Evaluator

if TYPE_CHECKING:
    from mteb.timing import TimingStack
    from mteb.types import Array

logger = logging.getLogger(__name__)


class ClusteringEvaluator(Evaluator):
    def __init__(
        self,
        *,
        hf_split: str,
        hf_subset: str,
        clustering_batch_size: int = 500,
        timer: TimingStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.clustering_batch_size = clustering_batch_size
        self.hf_split = hf_split
        self.hf_subset = hf_subset
        self.timer = timer

    def __call__(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self,
        embeddings: Array,
        labels: list[int],
        progress: str = "",
    ) -> list[int]:
        with self.timer(
            f"Scoring {progress}".strip(),
            split=self.hf_split,
            subset=self.hf_subset,
            log_message=f"Running clustering - Scoring {progress}...",
        ):
            clustering_model = cluster.MiniBatchKMeans(
                n_clusters=len(set(labels)),
                batch_size=self.clustering_batch_size,
                n_init="auto",
                compute_labels=True,
                random_state=self.seed,
            )
            clustering_model.fit(_to_numpy_compatible(embeddings))
        clustering_labels = clustering_model.labels_.tolist()
        predicted_labels = cast("list[int]", clustering_labels)
        return predicted_labels
