from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# Query ids are "<instance>::<n>": the instance tells which gallery the query is ranked against and which instance its
# AP is averaged into.
_INSTANCE_SEPARATOR = "::"


def _icir_average_precision(positive_ranks: list[int], num_positives: int) -> float:
    """Average precision as computed by the official i-CIR code (trapezoidal rule over the precision-recall curve).

    Args:
        positive_ranks: 0-based ranks of the positives in the ranking, in increasing order.
        num_positives: Total number of positives of the query.
    """
    if num_positives == 0:
        return 0.0
    recall_step = 1.0 / (num_positives + 1e-5)
    ap = 0.0
    for j, rank in enumerate(positive_ranks):
        precision_0 = 1.0 if rank == 0 else j / rank
        precision_1 = (j + 1) / (rank + 1)
        ap += (precision_0 + precision_1) * recall_step / 2.0
    return ap


class ICIRIT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ICIRIT2IRetrieval",
        description=(
            "i-CIR evaluates instance-level composed image retrieval: given an image of a specific object instance "
            "(e.g. a particular landmark, product or character) and a text modification (e.g. 'at night', 'as an "
            "action figure'), retrieve images that show the same instance with the modification applied. Each of the "
            "202 instances has its own database (960 to 10,088 images, 752,092 in total) of positives and curated "
            "visual, textual and composed hard negatives, and every query is ranked against its instance's database "
            "only. The main score is the i-CIR macro-mAP: average precision per query, averaged over the queries of "
            "an instance, then over instances."
        ),
        reference="https://arxiv.org/abs/2510.25387",
        dataset={
            # TODO: point to the MTEB-formatted copy of i-CIR once it is uploaded.
            "path": "billpsomas/icir-mteb",
            "revision": "main",
        },
        type="Any2AnyRetrieval",
        category="it2i",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="icir_macro_map",
        date=("2024-01-01", "2025-11-05"),
        domains=["Web", "Scene"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{psomas2025instancelevel,
  author = {Psomas, Bill and Retsinas, George and Efthymiadis, Nikos and Filntisis, Panagiotis and Avrithis, Yannis and Maragos, Petros and Chum, Ondrej and Tolias, Giorgos},
  booktitle = {The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  title = {Instance-Level Composed Image Retrieval},
  year = {2025},
}
""",
        prompt={
            "query": "Retrieve images of the same object instance as the given image, modified as the text describes.",
        },
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        # Rank every candidate of the query's gallery, so that the average precision sees every positive.
        max_gallery = 0
        for subset in self.dataset.values():
            for split in subset.values():
                if split.get("top_ranked"):
                    max_gallery = max(
                        max_gallery, *(len(v) for v in split["top_ranked"].values())
                    )
        self._top_k = max(self._top_k, max_gallery)

    def task_specific_scores(  # noqa: PLR6301
        self,
        scores: dict[str, dict[str, float]],
        qrels: dict[str, dict[str, int]],
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        per_instance: dict[str, list[float]] = defaultdict(list)
        for query_id, relevant in qrels.items():
            positives = {doc_id for doc_id, rel in relevant.items() if rel > 0}
            ranking = sorted(
                results.get(query_id, {}).items(), key=lambda kv: kv[1], reverse=True
            )
            positive_ranks = [
                rank for rank, (doc_id, _) in enumerate(ranking) if doc_id in positives
            ]
            ap = _icir_average_precision(positive_ranks, len(positives))
            per_instance[query_id.split(_INSTANCE_SEPARATOR)[0]].append(ap)
        instance_maps = [float(np.mean(aps)) for aps in per_instance.values()]
        return {
            "icir_macro_map": float(np.mean(instance_maps)),
            "icir_min_instance_map": float(np.min(instance_maps)),
        }
