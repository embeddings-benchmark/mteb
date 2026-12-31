"""Tests for retrieval judgments and reranking candidate statistics."""

from mteb.abstasks._statistics_calculation import (
    calculate_relevant_docs_statistics,
    calculate_top_ranked_statistics,
)
from mteb.mocks import MockRerankingTask


def test_queries_without_candidates() -> None:
    stats = calculate_top_ranked_statistics(
        top_ranked={"q1": ["d1", "d2"], "q2": [], "outside": ["d3"]},
        query_ids={"q1", "q2", "q3", "q4"},
        relevant_docs={"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d3": 1}, "q4": {}},
    )
    assert stats["num_queries_without_candidates"] == 2
    assert stats["num_top_ranked"] == 2
    assert stats["min_top_ranked_per_query"] == 0
    assert stats["average_top_ranked_per_query"] == 0.5
    assert stats["max_top_ranked_per_query"] == 2
    assert stats["average_relevant_docs_in_top_ranked_per_query"] == 1 / 3


def test_relevant_candidate_counts_require_positive_judgments() -> None:
    stats = calculate_top_ranked_statistics(
        top_ranked={"q1": ["d1"], "q2": ["d2"], "q3": ["d3"]},
        query_ids={"q1", "q2", "q3"},
        relevant_docs={"q1": {"d1": 1}, "q3": {"d3": 0}},
    )
    assert stats["num_top_ranked"] == 3
    assert stats["min_relevant_docs_in_top_ranked_per_query"] == 1
    assert stats["average_relevant_docs_in_top_ranked_per_query"] == 1.0
    assert stats["max_relevant_docs_in_top_ranked_per_query"] == 1


def test_no_positive_judgments() -> None:
    stats = calculate_top_ranked_statistics(
        top_ranked={"q1": ["d1"]}, query_ids={"q1"}, relevant_docs={"q1": {"d1": 0}}
    )
    assert stats["min_relevant_docs_in_top_ranked_per_query"] is None
    assert stats["average_relevant_docs_in_top_ranked_per_query"] is None
    assert stats["max_relevant_docs_in_top_ranked_per_query"] is None


def test_relevant_docs_missing_from_candidates() -> None:
    stats = calculate_top_ranked_statistics(
        top_ranked={"q1": ["d1", "d1", "d3", "d4"], "q2": ["d2"], "q3": []},
        query_ids={"q1", "q2", "q3"},
        relevant_docs={
            "q1": {"d1": 1, "d2": 2, "d3": 0, "d4": 2},
            "q2": {"d1": 1},
            "q3": {"d3": 1},
        },
    )
    assert stats["min_relevant_docs_in_top_ranked_per_query"] == 0
    assert stats["average_relevant_docs_in_top_ranked_per_query"] == 2 / 3
    assert stats["max_relevant_docs_in_top_ranked_per_query"] == 2
    assert stats["num_relevant_docs_not_in_top_ranked"] == 2
    assert stats["num_queries_without_candidates"] == 1


def test_empty_candidate_mapping() -> None:
    task = MockRerankingTask()
    task.load_data()
    task.dataset["default"]["test"]["top_ranked"] = {}
    stats = task._calculate_descriptive_statistics_from_split(split="test")
    candidates = stats["top_ranked_statistics"]
    assert candidates is not None
    assert candidates["num_queries_without_candidates"] == 2
    assert candidates["num_top_ranked"] == 0


def test_no_missing_ids() -> None:
    relevant_docs = {"q1": {"d1": 1, "d2": 1}, "q2": {"d2": 1}}
    stats = calculate_relevant_docs_statistics(
        relevant_docs, query_ids={"q1", "q2"}, corpus_ids={"d1", "d2"}
    )
    assert stats["num_missing_query_ids"] == 0
    assert stats["num_missing_corpus_ids"] == 0


def test_missing_query_id() -> None:
    relevant_docs = {"q1": {"d1": 1}, "q_missing": {"d1": 1}}
    stats = calculate_relevant_docs_statistics(
        relevant_docs, query_ids={"q1"}, corpus_ids={"d1"}
    )
    assert stats["num_missing_query_ids"] == 1
    assert stats["num_missing_corpus_ids"] == 0


def test_missing_corpus_id() -> None:
    relevant_docs = {"q1": {"d1": 1, "d_missing": 1}}
    stats = calculate_relevant_docs_statistics(
        relevant_docs, query_ids={"q1"}, corpus_ids={"d1"}
    )
    assert stats["num_missing_query_ids"] == 0
    assert stats["num_missing_corpus_ids"] == 1


def test_missing_corpus_id_with_score_zero_is_counted() -> None:
    # Dangling references are counted regardless of relevance score:
    # a qrel-referenced corpus ID absent from the corpus is reported even at score 0.
    relevant_docs = {"q1": {"d1": 1, "d_missing": 0}}
    stats = calculate_relevant_docs_statistics(
        relevant_docs, query_ids={"q1"}, corpus_ids={"d1"}
    )
    assert stats["num_missing_corpus_ids"] == 1


def test_repeated_missing_ids_are_counted_once() -> None:
    # d_missing is referenced by two queries; both query IDs are missing.
    # Counts must be UNIQUE IDs, not qrel rows.
    relevant_docs = {
        "q_missing": {"d_missing": 1, "d1": 1},
        "q_missing_2": {"d_missing": 1},
    }
    stats = calculate_relevant_docs_statistics(
        relevant_docs, query_ids={"q1"}, corpus_ids={"d1"}
    )
    assert stats["num_missing_query_ids"] == 2  # q_missing, q_missing_2
    assert stats["num_missing_corpus_ids"] == 1  # d_missing (deduplicated)


def test_unique_relevant_docs_ignores_zero_judgments() -> None:
    relevant_docs = {"q1": {"d1": 1, "d2": 0}, "q2": {"d1": 1, "d3": 0}}
    stats = calculate_relevant_docs_statistics(
        relevant_docs, query_ids={"q1", "q2"}, corpus_ids={"d1", "d2", "d3"}
    )
    assert stats["num_relevant_docs"] == 2
    assert stats["unique_relevant_docs"] == 1


def test_negative_judgments_count_for_missing_ids_but_not_relevance() -> None:
    stats = calculate_relevant_docs_statistics(
        relevant_docs={
            "q1": {"d1": 1, "d2": 2, "missing": -1},
            "q2": {"d1": 1, "d3": 0},
            "q3": {"d2": -1, "d3": -1},
        },
        query_ids={"q1", "q2", "q3"},
        corpus_ids={"d1", "d2", "d3"},
    )
    assert stats["num_relevant_docs"] == 3
    assert stats["unique_relevant_docs"] == 2
    assert stats["min_relevant_docs_per_query"] == 0
    assert stats["average_relevant_docs_per_query"] == 1.0
    assert stats["max_relevant_docs_per_query"] == 2
    assert stats["num_missing_corpus_ids"] == 1
