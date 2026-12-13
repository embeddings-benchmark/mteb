from __future__ import annotations

from typing import TYPE_CHECKING, Any

from datasets import load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

# Cut-offs reported by the official FDCA evaluation (R@1, R@5, R@10, R@50).
_OFFICIAL_K_VALUES = (1, 5, 10, 50)
_METRIC_PREFIX = "ref_excluded_recall_at_"


class FineCVRVT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FineCVRVT2VRetrieval",
        description=(
            "FineCVR-1M is a fine-grained composed video retrieval benchmark: given "
            "a reference video and a modification text, retrieve the target video "
            "that reflects the requested change. This task uses the complete "
            "official test split (10,043 triplets over 13,046 clips from "
            "ActivityNet, Action Genome, MSR-VTT and HVU), with each clip "
            "represented by its 8 officially released frames packed into a 2 fps "
            "video. Triplets sharing a reference clip and modification text are "
            "merged into one query with all their targets relevant (10,038 "
            "queries). Every query is ranked against all 13,046 test clips. The "
            "main score, ref_excluded_recall_at_5, follows the official FDCA "
            "protocol: the query's reference clip is removed from its ranking and "
            "recall is computed per original triplet. Standard MTEB metrics, "
            "computed with the reference clip left in the candidate pool, are "
            "reported alongside."
        ),
        reference="https://github.com/May2333/FDCA",
        dataset={
            "path": "myang333/FineCVRVT2VRetrieval",
            "revision": "7ba2d57075335d3d6ffd300845dc0c8bc962f145",
        },
        type="Any2AnyRetrieval",
        category="vt2v",
        modalities=["video", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ref_excluded_recall_at_5",
        date=("2025-02-22", "2025-02-22"),
        domains=["Web", "Activity"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{wu_learning_2025,
  author = {Yue Wu and Zhaobo Qi and Yiling Wu and Junshu Sun and Yaowei Wang and Shuhui Wang},
  journal = {ICLR},
  title = {Learning Fine-Grained Representations through Textual Token Disentanglement in Composed Video Retrieval},
  year = {2025},
}
""",
        prompt={
            "query": "Given a reference video and a modification text, retrieve the video that reflects the requested change."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        super().load_data(num_proc=num_proc, **kwargs)
        # One row per official test triplet: which merged query it belongs to,
        # its reference clip (excluded from that query's ranking) and its target.
        self._triplets = {
            split: load_dataset(
                self.metadata.dataset["path"],
                "triplets",
                split=split,
                revision=self.metadata.dataset["revision"],
            )
            for split in self.eval_splits
        }

    def task_specific_scores(
        self,
        scores: dict[str, dict[str, float]],
        qrels: dict[str, dict[str, int]],
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        return ref_excluded_recall(self._triplets[hf_split], results)


def ref_excluded_recall(
    triplets: Iterable[Mapping[str, str]],
    results: dict[str, dict[str, float]],
    k_values: tuple[int, ...] = _OFFICIAL_K_VALUES,
) -> dict[str, float]:
    """Official FDCA recall: per triplet, drop the reference clip from the
    ranking, then count a hit if the triplet's target is within the top k.

    Triplets that were merged into one query share that query's ranking, which
    matches FDCA, where identical (reference, text) inputs give identical
    rankings. Ties are broken by document id, as in the MTEB evaluator.
    """
    max_k = max(k_values)
    top: dict[str, list[str]] = {}
    hits = dict.fromkeys(k_values, 0)
    n = 0
    for row in triplets:
        qid, ref, target = row["query-id"], row["reference-id"], row["target-id"]
        if qid not in top:
            ranked = sorted(
                results.get(qid, {}).items(),
                key=lambda item: (item[1], item[0]),
                reverse=True,
            )
            top[qid] = [doc for doc, _ in ranked if doc != ref][:max_k]
        ranking = top[qid]
        rank = ranking.index(target) if target in ranking else None
        for k in k_values:
            hits[k] += rank is not None and rank < k
        n += 1
    return {f"{_METRIC_PREFIX}{k}": hits[k] / n for k in k_values}
