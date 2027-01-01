from __future__ import annotations

import re
from typing import Any

from datasets import Dataset, load_dataset

from mteb._evaluators.retrieval_metrics import (
    calculate_retrieval_scores,
    make_score_dict,
)
from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX_CITATION = r"""
@article{kim_scholarcatalyst_2026,
  author = {Kim, Sohyeon and Lee, Yoonho and Liu, Bo and Ko, Dayoon and Shao, Rulin and Kim, Seungone and Neubig, Graham and Koh, Pang Wei and Chowdhery, Aakanksha and Asai, Akari and Khattab, Omar and Choi, Yejin and Kim, Gunhee and Finn, Chelsea},
  journal = {arXiv preprint arXiv:2610.02202},
  title = {ScholarCatalyst: A Benchmark for Retrieving Papers That Inspire New Research},
  year = {2026},
}
"""

_QUERY_PROMPT = (
    "Given a scientific research question, retrieve papers that could inspire or contribute to "
    "answering the question, including relevant background knowledge, methods, and ideas."
)

_DATASET = {
    "path": "ScholarCatalyst/ScholarCatalyst",
    "revision": "a5a73467500ada90db4e7641e0697a9591e41a4e",
}


def _positive_id(positive: str | dict[str, str]) -> str:
    return positive["id"] if isinstance(positive, dict) else positive


def _parse_year_month(date: object, document_id: str = "") -> tuple[int, int] | None:
    text = str(date) if date else ""
    if not text:
        match = re.match(r"^arxiv_(\d{2})(\d{2})\.\d+", document_id)
        if match:
            year = int(match.group(1))
            return (2000 + year if year <= 30 else 1900 + year), int(match.group(2))
        return None
    match = re.match(r"^(\d{4})(?:-(\d{2}))?", text)
    if match:
        return int(match.group(1)), int(match.group(2) or 0)
    return None


def _is_valid_candidate(
    document: tuple[int, int] | None, query: tuple[int, int] | None
) -> bool:
    """A paper published in a later month than the query paper is not a valid candidate."""
    if document is None or query is None:
        return True
    if document[0] != query[0]:
        return document[0] < query[0]
    return document[1] == 0 or query[1] == 0 or document[1] <= query[1]


def _max_removed_documents(
    document_dates: dict[str, Any], query_dates: list[Any]
) -> int:
    """The most documents the pre discovery cutoff removes for any of the given queries."""
    documents = [
        _parse_year_month(date, document_id)
        for document_id, date in document_dates.items()
    ]
    removed = 0
    for query in {_parse_year_month(date) for date in query_dates}:
        removed = max(
            removed,
            sum(not _is_valid_candidate(document, query) for document in documents),
        )
    return removed


def _top_without_source(
    ranking: list[tuple[str, float]], depth: int, source_paper: str | None
) -> dict[str, float]:
    """Keep the `depth` best documents, then drop the query's own source paper."""
    best = sorted(ranking, key=lambda item: item[1], reverse=True)[:depth]
    return {
        document_id: score for document_id, score in best if document_id != source_paper
    }


class ScholarCatalystRetrievalBase(AbsTaskRetrieval):
    query_type: str = ""
    relevance_config: str = ""

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        path = self.metadata.dataset["path"]
        revision = self.metadata.dataset["revision"]

        corpus = load_dataset(path, "corpus", split="test", revision=revision)
        self.document_dates = dict(zip(corpus["id"], corpus["published"], strict=True))
        corpus = corpus.select_columns(["id", "title", "text"])

        all_queries = load_dataset(path, "queries", split="test", revision=revision)
        self.query_dates = {row["id"]: row["paper_published"] for row in all_queries}
        self.query_paper_ids = {row["id"]: row["paper_id"] for row in all_queries}
        relevance = load_dataset(
            path, self.relevance_config, split="test", revision=revision
        )

        relevant_docs = {
            row["query_id"]: {_positive_id(p): 1 for p in row["positive_docs"]}
            for row in relevance
        }
        queries = Dataset.from_list(
            [
                {"id": row["id"], "text": row["question"]}
                for row in all_queries
                if row["type"] == self.query_type and row["id"] in relevant_docs
            ]
        )

        # Search deeper by the documents the cutoff can remove, so that
        # `max(k_values)` documents are left after filtering.
        self._top_k = max(self.k_values) + _max_removed_documents(
            self.document_dates,
            [self.query_dates[query_id] for query_id in queries["id"]],
        )

        self.dataset = {
            "default": {
                split: {
                    "corpus": corpus,
                    "queries": queries,
                    "relevant_docs": relevant_docs,
                    "top_ranked": None,
                }
                for split in self.eval_splits
            }
        }
        self.data_loaded = True

    def task_specific_scores(
        self,
        scores: dict[str, dict[str, float]],
        qrels: dict[str, dict[str, int]],
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        """Metrics under the pre discovery cutoff, replacing the standard metric keys.

        The cutoff removes papers published after the query paper, the ranking is cut to
        `max(k_values)` documents, and the query's own source paper is dropped.
        """
        k_values = list(self.k_values)
        depth = max(k_values)
        cutoff_results = {}
        full_results = {}
        for query_id, ranking in results.items():
            query_date = _parse_year_month(self.query_dates.get(query_id))
            source_paper = self.query_paper_ids.get(query_id)
            cutoff_results[query_id] = _top_without_source(
                [
                    (document_id, score)
                    for document_id, score in ranking.items()
                    if _is_valid_candidate(
                        _parse_year_month(
                            self.document_dates.get(document_id), document_id
                        ),
                        query_date,
                    )
                ],
                depth,
                source_paper,
            )
            full_results[query_id] = _top_without_source(
                list(ranking.items()), depth, source_paper
            )
        cutoff = calculate_retrieval_scores(cutoff_results, qrels, k_values)
        no_cutoff = calculate_retrieval_scores(full_results, qrels, k_values)
        task_scores = make_score_dict(
            ndcg=cutoff.ndcg,
            _map=cutoff.map,
            recall=cutoff.recall,
            precision=cutoff.precision,
            mrr=cutoff.mrr,
            naucs=cutoff.naucs,
            naucs_mrr=cutoff.naucs_mrr,
            hit_rate=cutoff.hit_rate,
            task_scores={},
            classification=cutoff.classification,
        )
        task_scores["ndcg_at_10_no_cutoff"] = no_cutoff.ndcg["NDCG@10"]
        task_scores["recall_at_100_no_cutoff"] = no_cutoff.recall["Recall@100"]
        return task_scores


class ScholarCatalystCoreRetrieval(ScholarCatalystRetrievalBase):
    query_type = "core_query"
    relevance_config = "core_query"
    metadata = TaskMetadata(
        name="ScholarCatalyst-Core",
        dataset=_DATASET,
        reference="https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst",
        description=(
            "ScholarCatalyst core queries. A core research query asks which prior ideas could help address "
            "the central research question of a recent paper. The relevant documents are the earlier papers "
            "that inspired it, as listed by the paper authors. "
            "Scores use a pre discovery setting: papers published after the month of the query paper, "
            "and the query paper itself, are removed."
        ),
        type="Retrieval",
        prompt={"query": _QUERY_PROMPT},
        category="t2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2025-01-02", "2026-08-14"),
        domains=["Academic", "Written"],
        task_subtypes=["Article retrieval"],
        license="cc-by-nc-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="LM-generated and verified",
        modalities=["text"],
        bibtex_citation=_BIBTEX_CITATION,
    )


class ScholarCatalystSubfieldRetrieval(ScholarCatalystRetrievalBase):
    query_type = "subfield_query"
    relevance_config = "subfield_query"
    metadata = TaskMetadata(
        name="ScholarCatalyst-Subfield",
        dataset=_DATASET,
        reference="https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst",
        description=(
            "ScholarCatalyst subfield queries. A subfield specific query approaches the central research question "
            "of a recent paper from a particular research subfield, asking which prior ideas could help advance "
            "the project from that perspective. The relevant documents are the earlier papers that inspired it, "
            "as listed by the paper authors. Each source paper contributes one core query and one or more "
            "subfield specific queries. "
            "Scores use a pre discovery setting: papers published after the month of the query paper, "
            "and the query paper itself, are removed."
        ),
        type="Retrieval",
        prompt={"query": _QUERY_PROMPT},
        category="t2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2025-01-02", "2026-08-14"),
        domains=["Academic", "Written"],
        task_subtypes=["Article retrieval"],
        license="cc-by-nc-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="LM-generated and verified",
        modalities=["text"],
        bibtex_citation=_BIBTEX_CITATION,
    )
