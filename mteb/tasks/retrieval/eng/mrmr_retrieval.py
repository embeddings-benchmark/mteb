"""MRMR retrieval, adapted from dukesun99's PR #4962 and the MRMR authors' evaluators."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from statistics import fmean
from typing import TYPE_CHECKING, Any

from datasets import Dataset, Value, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mteb.types import RelevantDocumentsType


def _candidates(
    corpus: Dataset, qrels: Dataset, query_ids: Iterable[str]
) -> tuple[dict[str, str], dict[str, dict[str, int]], dict[str, list[str]]]:
    # All original gold IDs end in "_1". Text-derived IDs remove this cue from order and ties.
    documents = {}
    groups = defaultdict(list)
    remap = {}
    for src, text in zip(corpus["id"], corpus["text"], strict=True):
        qid, _ = src.rsplit("_", 1)
        doc = hashlib.sha256(text.encode()).hexdigest()
        documents[doc] = text
        groups[qid].append(doc)
        remap[src] = doc
    positives = {}
    for row in qrels:
        qid = str(row["query-id"])
        src = str(row["corpus-id"])
        if qid in positives or row["score"] != 1 or src.rsplit("_", 1)[0] != qid:
            raise ValueError(f"Invalid MRMR label for query {qid}")
        positives[qid] = {remap[src]: 1}
    if set(query_ids) != set(groups) or groups.keys() != positives.keys():
        raise ValueError("MRMR queries, candidate groups and labels do not agree")
    if any(len(ids) != 4 or len(set(ids)) != 4 for ids in groups.values()):
        raise ValueError("Expected four distinct MRMR candidates per image")
    return documents, positives, {qid: sorted(ids) for qid, ids in groups.items()}


_BIBTEX = r"""
@misc{zhang_mrmr_2025,
  archiveprefix = {arXiv},
  author = {Siyue Zhang and Yuan Gao and Xiao Zhou and Yilun Zhao and Tingyu Song and Arman Cohan and Anh Tuan Luu and Chen Zhao},
  eprint = {2510.09510},
  primaryclass = {cs.IR},
  title = {MRMR: A Realistic and Expert-Level Multidisciplinary Benchmark for Reasoning-Intensive Multimodal Retrieval},
  url = {https://arxiv.org/abs/2510.09510},
  year = {2025},
}
"""


class _MRMRRetrieval(AbsTaskRetrieval):
    _categories: dict[str, str]

    def _read(self, name: str, num_proc: int | None) -> Dataset:
        source = self.metadata.dataset
        return load_dataset(
            source["path"],
            name,
            revision=source["revision"],
            split="test",
            num_proc=num_proc,
        )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        # The authors' dual encoders use the original document images. The
        # separate "vision" field also renders the text, even for text-only rows.
        columns = ["id", "text", "image"]
        corpus = self._read("corpus", num_proc).select_columns(columns)
        queries = self._read("query", num_proc)
        if "category" in queries.column_names:
            self._categories = dict(
                zip(queries["id"], queries["category"], strict=True)
            )
        queries = queries.select_columns(columns)
        qrels = self._read("qrels", num_proc)
        relevant: dict[str, dict[str, int]] = {}
        # Theorem uses query_id/corpus_id, Design and Traffic use hyphens.
        sep = "_" if "query_id" in qrels.column_names else "-"
        for row in qrels:
            qid = str(row[f"query{sep}id"])
            relevant.setdefault(qid, {})[str(row[f"corpus{sep}id"])] = int(row["score"])

        self.dataset = {
            "default": {
                "test": RetrievalSplitData(
                    corpus=corpus,
                    queries=queries,
                    relevant_docs=relevant,
                    top_ranked=None,
                )
            }
        }
        self.data_loaded = True


class MRMRNegationRetrieval(_MRMRRetrieval):
    metadata = TaskMetadata(
        name="MRMRNegationRetrieval",
        description=(
            "Given a COCO image, retrieve the one contradictory description among four "
            "texts generated from object annotations. Three are consistent with the image. "
            "The 200 candidate sets are scored by Hit@1."
        ),
        reference="https://arxiv.org/abs/2510.09510",
        dataset={
            "path": "MRMRbenchmark/negation",
            "revision": "ee5e669c8b257790a9c66c4d9464f6d77f33636b",
        },
        type="Any2AnyRetrieval",
        category="i2t",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_1",
        date=("2025-01-01", "2025-10-01"),
        domains=["Scene"],
        task_subtypes=["Reasoning as Retrieval", "Image Text Retrieval"],
        license="mit",
        annotations_creators="derived",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Given an image, retrieve descriptions that have contradictory information with the image."
        },
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        queries = (
            self._read("query", num_proc)
            .select_columns(["id", "image"])
            .cast_column("id", Value("string"))
        )
        documents, relevant, candidates = _candidates(
            self._read("corpus", num_proc).select_columns(["id", "text"]),
            self._read("qrels", num_proc),
            queries["id"],
        )
        ids = sorted(documents)
        corpus = Dataset.from_dict({"id": ids, "text": [documents[i] for i in ids]})
        self.dataset = {
            "default": {
                "test": RetrievalSplitData(
                    corpus=corpus,
                    queries=queries,
                    relevant_docs=relevant,
                    top_ranked=candidates,
                )
            }
        }
        self.data_loaded = True


class MRMRDesignRetrieval(_MRMRRetrieval):
    metadata = TaskMetadata(
        name="MRMRDesignRetrieval",
        description="Retrieve Formula SAE requirements violated by the vehicle design in the image and accompanying case description.",
        reference="https://arxiv.org/abs/2510.09510",
        dataset={
            "path": "MRMRbenchmark/design",
            "revision": "fc6325cdffd332e69da9144d55a0fdb4cfb98848",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2025-01-01", "2025-10-01"),
        domains=["Engineering"],
        task_subtypes=["Reasoning as Retrieval", "Image Text Retrieval"],
        license="mit",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Given a vehicle design, retrieve the design requirements that it violates."
        },
    )


class MRMRTheoremRetrieval(_MRMRRetrieval):
    metadata = TaskMetadata(
        name="MRMRTheoremRetrieval",
        description="Retrieve theorems needed to solve illustrated problems in mathematics, physics, engineering and business. All domains share one corpus. The score averages over all 512 published queries, including one repeated problem with different judgments.",
        reference="https://arxiv.org/abs/2510.09510",
        dataset={
            "path": "MRMRbenchmark/theorem",
            "revision": "2a4b0d370ed0e2d322cf092ab1d35348997b3fed",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2025-01-01", "2025-10-01"),
        domains=["Academic"],
        task_subtypes=["Reasoning as Retrieval", "Image Text Retrieval"],
        license="mit",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve relevant theorems that are involved in solving the problem."
        },
    )

    def task_specific_scores(
        self,
        scores: dict[str, dict[str, float]],
        qrels: RelevantDocumentsType,
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        """Report Table 3's four domain scores after ranking against the full corpus."""
        # Follow category_map in the authors' TheoremAny2AnyRetrieval.
        domains = {
            "Accounting": "business",
            "Finance": "business",
            "Manage": "business",
            "Marketing": "business",
            "Economics": "business",
            "Electronics": "engineering",
            "Computer_Science": "engineering",
            "Mechanical_Engineering": "engineering",
            "Materials": "engineering",
            "Architecture_and_Engineering": "engineering",
            "Math": "math",
            "Physics": "physics",
            "Energy_and_Power": "physics",
        }
        grouped: dict[str, list[float]] = defaultdict(list)
        for qid, row in scores.items():
            domain = domains[self._categories[qid]]
            grouped[domain].append(row["ndcg_cut_10"])
        return {
            f"{domain}_ndcg_at_10": fmean(values) for domain, values in grouped.items()
        }


class MRMRTrafficRetrieval(_MRMRRetrieval):
    metadata = TaskMetadata(
        name="MRMRTrafficRetrieval",
        description="Retrieve the Singapore driving rules violated in the illustrated traffic scenario. Several rules can apply to one scenario.",
        reference="https://arxiv.org/abs/2510.09510",
        dataset={
            "path": "MRMRbenchmark/traffic",
            "revision": "5de2aa10c61753c2c23cbf8c42b2743859c709a5",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2025-01-01", "2025-10-01"),
        domains=["Scene"],
        task_subtypes=["Reasoning as Retrieval", "Image Text Retrieval"],
        license="mit",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Given a traffic case, retrieve the driving rule documents that it violates."
        },
    )
