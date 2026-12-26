import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset
from scipy.stats import sem

import mteb
from mteb._evaluators import RetrievalEvaluator
from mteb._evaluators.retrieval_metrics import (
    calculate_retrieval_scores,
    classification_scores,
    make_score_dict,
    per_query_scores,
)
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.mocks.mock_tasks.retrieval import general_args
from mteb.models.search_wrappers import (
    SearchCrossEncoderWrapper,
    SearchEncoderWrapper,
    _top_k_documents,
)
from mteb.models.sentence_transformer_wrapper import MultiVectorSearchEncoderWrapper
from mteb.similarity_functions import cos_sim, max_sim
from mteb.timing import TimingStack

TOL = 0.0001


class TestRetrievalEvaluator:
    metadata = TaskMetadata(
        type="Retrieval",
        name="MockRetrievalTask",
        main_score="ndcg_at_10",
        **general_args,
    )

    def setup_method(self):
        """Setup any state tied to the execution of the given method in a class.

        setup_method is invoked for every test method of a class.
        """

        self.evaluator = RetrievalEvaluator(
            corpus=None,
            queries=None,
            task_metadata=self.metadata,
            hf_split=None,
            hf_subset=None,
            instructions=None,
            top_ranked=None,
            qid=None,
            top_k=5,
            timer=TimingStack(),
        )

    @pytest.mark.parametrize(
        ("relevant_docs", "results", "ignore_identical_ids", "expected_metrics"),
        [
            (
                # Qid: {Docid: Relevance}
                {
                    "0": {"0": 1, "1": 1},
                    "1": {"1": 1},
                },
                {
                    "0": {"0": 1.0, "1": 0.9, "2": 0.8},
                    "1": {"0": 0.0, "1": 1.0, "2": 0.0},
                },
                False,
                {
                    "ndcg": {"NDCG@1": 1.0, "NDCG@2": 1.0, "NDCG@3": 1.0},
                    "map": {"MAP@1": 0.75, "MAP@2": 1.0, "MAP@3": 1.0},
                    "recall": {"Recall@1": 0.75, "Recall@2": 1.0, "Recall@3": 1.0},
                    "precision": {"P@1": 1.0, "P@2": 0.75, "P@3": 0.5},
                    "task_specific": {},
                },
            ),
            # Test no self retrieval
            (
                # Qid: {Docid: Relevance}
                {
                    "0": {"0": 1, "1": 1},
                    "1": {"1": 1},
                },
                {
                    "0": {"0": 1.0, "1": 0.9, "2": 0.8},
                    "1": {"0": 0.0, "1": 1.0, "2": 0.0},
                },
                True,
                {
                    "ndcg": {"NDCG@1": 0.5, "NDCG@2": 0.30657, "NDCG@3": 0.30657},
                    "map": {"MAP@1": 0.25, "MAP@2": 0.25, "MAP@3": 0.25},
                    "recall": {"Recall@1": 0.25, "Recall@2": 0.25, "Recall@3": 0.25},
                    "precision": {"P@1": 0.5, "P@2": 0.25, "P@3": 0.16667},
                    "task_specific": {},
                },
            ),
        ],
    )
    def test_metrics_at_k(
        self, relevant_docs, results, ignore_identical_ids, expected_metrics
    ):
        (
            all_scores,
            ndcg,
            _map,
            recall,
            precision,
            naucs,
            mrr,
            naucs_mrr,
            hit_rate,
            classification,
        ) = self.evaluator.evaluate(
            relevant_docs,
            results,
            [1, 2, 3],
            ignore_identical_ids=ignore_identical_ids,
        )

        assert ndcg == expected_metrics["ndcg"]
        assert _map == expected_metrics["map"]
        assert recall == expected_metrics["recall"]
        assert precision == expected_metrics["precision"]

    def test_repeated_cutoffs_count_each_query_once(self):
        class RepeatedCutoffsTask(MockRetrievalTask):
            k_values = (5, 1, 5)

        task = RepeatedCutoffsTask()
        assert task.k_values == (1, 5)

        qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
        results = {"q1": {"a": 1.0}, "q2": {"a": 1.0}}

        scores = self.evaluator.evaluate(qrels, results, task.k_values)

        assert scores.naucs_mrr["nAUC_MRR@5_max"] == pytest.approx(0.0)
        assert scores.ndcg == {"NDCG@5": 0.5, "NDCG@1": 0.5}
        assert scores.recall["Recall@5"] == 0.5
        assert scores.map["MAP@5"] == 0.5
        assert scores.precision["P@5"] == 0.1
        assert scores.hit_rate["HitRate@5"] == 0.5

    @pytest.mark.parametrize(
        ("results", "expected_docs"),
        [
            # The query matched itself: dropping it leaves the other max(k) docs.
            ({"q": {"q": 1.0, "a": 0.9, "b": 0.8, "c": 0.7}}, {"a", "b", "c"}),
            # No self-match in the extra document: trim the lowest score.
            ({"q": {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}}, {"a", "b", "c"}),
            # Ties at the cutoff break on document id, as in trec_eval.
            ({"q": {"q": 1.0, "a": 0.9, "b": 0.5, "c": 0.5}}, {"a", "c"}),
        ],
    )
    def test_ignore_identical_ids_keeps_max_k_results(self, results, expected_docs):
        k_values = [1, len(expected_docs)]
        self.evaluator.evaluate(
            {"q": {"a": 1}}, results, k_values, ignore_identical_ids=True
        )

        assert set(results["q"]) == expected_docs

    @pytest.mark.parametrize(
        ("results", "ignore_identical_ids", "expected_metrics"),
        [
            (
                # Dropping the identical id keeps the extra document for the skip:
                # "x" is skipped, "gold" ends up at rank 2.
                {"q": {"q": 1.0, "x": 0.9, "a": 0.8, "gold": 0.7}},
                True,
                {
                    "ndcg": {"NDCG@1": 0.0, "NDCG@2": 0.63093},
                    "map": {"MAP@1": 0.0, "MAP@2": 0.5},
                    "recall": {"Recall@1": 0.0, "Recall@2": 1.0},
                    "precision": {"P@1": 0.0, "P@2": 0.5},
                    "mrr": {"MRR@1": 0.0, "MRR@2": 0.5},
                    "hit_rate": {"HitRate@1": 0.0, "HitRate@2": 1.0},
                },
            ),
            (
                # Ties at rank one break on document id, as in trec_eval:
                # "x" is skipped, "gold" ends up at rank 1.
                {"q": {"gold": 1.0, "x": 1.0, "a": 0.5}},
                False,
                {
                    "ndcg": {"NDCG@1": 1.0, "NDCG@2": 1.0},
                    "map": {"MAP@1": 1.0, "MAP@2": 1.0},
                    "recall": {"Recall@1": 1.0, "Recall@2": 1.0},
                    "precision": {"P@1": 1.0, "P@2": 0.5},
                    "mrr": {"MRR@1": 1.0, "MRR@2": 1.0},
                    "hit_rate": {"HitRate@1": 1.0, "HitRate@2": 1.0},
                },
            ),
        ],
    )
    def test_skip_first_result_keeps_max_k_results(
        self, results, ignore_identical_ids, expected_metrics
    ):
        (
            all_scores,
            ndcg,
            _map,
            recall,
            precision,
            naucs,
            mrr,
            naucs_mrr,
            hit_rate,
            _classification,
        ) = self.evaluator.evaluate(
            {"q": {"gold": 1}},
            results,
            [1, 2],
            ignore_identical_ids=ignore_identical_ids,
            skip_first_result=True,
        )

        assert ndcg == expected_metrics["ndcg"]
        assert _map == expected_metrics["map"]
        assert recall == expected_metrics["recall"]
        assert precision == expected_metrics["precision"]
        assert mrr == expected_metrics["mrr"]
        assert hit_rate == expected_metrics["hit_rate"]

    def test_results_untouched_without_ignore_identical_ids(self):
        results = {"q": {"q": 1.0, "a": 0.9, "b": 0.8, "c": 0.7}}
        self.evaluator.evaluate({"q": {"a": 1}}, results, [1, 3])

        assert set(results["q"]) == {"q", "a", "b", "c"}

    @pytest.mark.parametrize(
        ("ignore_identical_ids", "expected_naucs"),
        [
            (
                True,
                {
                    "nAUC_NDCG@3_max": 0.55748,
                    "nAUC_NDCG@3_std": 0.18322,
                    "nAUC_NDCG@3_diff1": 0.19869,
                },
            ),
            (
                False,
                {
                    "nAUC_NDCG@3_max": 0.8937667028858531,
                    "nAUC_NDCG@3_std": 0.9125701917627439,
                    "nAUC_NDCG@3_diff1": 0.9316395844410514,
                },
            ),
        ],
    )
    def test_n_auc(self, ignore_identical_ids, expected_naucs):
        relevant_docs = {
            "0": {"0": 1, "1": 1},
            "1": {"0": 1},
            "2": {"0": 1, "1": 1, "2": 1},
            "3": {"0": 1},
            "4": {"0": 1, "1": 1},
        }
        results = {
            "0": {"0": 0.8, "1": 0.3, "2": 0.4},
            "1": {"0": 0.5, "1": 0.8, "2": 0.4},
            "2": {"0": 0.9, "1": 0.3, "2": 0.3},
            "3": {"0": 0.1, "1": 0.2, "2": 0.2},
            "4": {"0": 0.5, "1": 0.4, "2": 0.5},
        }

        (
            all_scores,
            ndcg,
            _map,
            recall,
            precision,
            naucs,
            mrr,
            naucs_mrr,
            hit_rate,
            classification,
        ) = self.evaluator.evaluate(
            relevant_docs,
            results,
            [1, 2, 3],
            ignore_identical_ids=ignore_identical_ids,
        )
        aucs = ["nAUC_NDCG@3_max", "nAUC_NDCG@3_std", "nAUC_NDCG@3_diff1"]
        for auc in aucs:
            assert naucs[auc] == pytest.approx(expected_naucs[auc], TOL)


METADATA = TaskMetadata(
    type="Retrieval",
    name="MockRetrievalTask",
    main_score="ndcg_at_10",
    **general_args,
)
CORPUS = Dataset.from_dict(
    {"id": [f"d{i}" for i in range(10)], "text": [f"document {i}" for i in range(10)]}
)
QUERIES = Dataset.from_dict(
    {"id": [f"q{i}" for i in range(3)], "text": [f"query {i}" for i in range(3)]}
)
TOP_RANKED = {f"q{i}": ["d0", "d1", "d2"] for i in range(3)}
ENCODE_KWARGS = {"batch_size": 4, "show_progress_bar": False}


class _DenseEncoder:
    mteb_model_meta = None

    def encode(self, inputs, **kwargs: Any):
        return torch.randn(sum(len(batch["text"]) for batch in inputs), 8)

    def similarity(self, embeddings1, embeddings2):
        return cos_sim(embeddings1, embeddings2)


class _MultiVectorModel:
    def similarity(self, embeddings1, embeddings2):
        pad = lambda embeddings: torch.nn.utils.rnn.pad_sequence(  # noqa: E731
            list(embeddings), batch_first=True
        )
        return max_sim(pad(embeddings1), pad(embeddings2))


class _MultiVectorWrapper(MultiVectorSearchEncoderWrapper):
    corpus_chunk_size = 4

    def __init__(self):
        self.model = _MultiVectorModel()

    def _encode(self, inputs, **kwargs: Any):
        return [torch.randn(3, 8) for batch in inputs for _ in batch["text"]]

    def similarity(self, embeddings1, embeddings2):
        return self.model.similarity(embeddings1, embeddings2)


class _InMemoryIndex:
    """Minimal `IndexEncoderSearchProtocol` backend (full corpus search only)."""

    def __init__(self):
        self.embeddings = None

    def add_documents(self, embeddings, idxs):
        self.embeddings = torch.as_tensor(embeddings)

    def search(
        self, embeddings, top_k, similarity_fn, top_ranked=None, query_idx_to_id=None
    ):
        scores = torch.as_tensor(similarity_fn(embeddings, self.embeddings))
        values, indices = torch.topk(scores, min(top_k, scores.shape[1]), dim=1)
        return values.tolist(), indices.tolist()

    def clear(self):
        self.embeddings = None


class _PlainSearchModel:
    """A `SearchProtocol` model that isn't one of mteb's search wrappers."""

    mteb_model_meta = None

    def index(self, corpus, **kwargs: Any):
        self.corpus_ids = list(corpus["id"])

    def search(self, queries, **kwargs: Any):
        return {qid: {self.corpus_ids[0]: 1.0} for qid in queries["id"]}


def test_retrieval_without_cutoff_one() -> None:
    class RetrievalAtTen(MockRetrievalTask):
        k_values = (10,)

    scores = RetrievalAtTen().evaluate(_PlainSearchModel(), encode_kwargs={})["default"]

    assert scores["main_score"] == scores["ndcg_at_10"] == 0.5
    assert scores["recall_at_10"] == 0.5
    assert "recall_at_1" not in scores
    assert "accuracy" not in scores


@pytest.mark.parametrize("top_k", [0, 2, 10])
def test_top_k_documents_preserves_scores(top_k: int) -> None:
    ids = ["a", "10", "2", "é"]
    scores = torch.tensor(
        [[2, -1, -1, -1], [2, 1 + 2**-30, 1, 0], [0, 0, 0, 0]], dtype=torch.float64
    )

    values, indices = _top_k_documents(scores, ids, top_k)

    for row, (values_row, indices_row) in enumerate(zip(values, indices, strict=True)):
        expected = sorted(zip(scores[row].tolist(), ids, strict=True), reverse=True)[
            :top_k
        ]
        actual = [
            (score, ids[i]) for score, i in zip(values_row, indices_row, strict=True)
        ]
        assert sorted(actual, reverse=True) == expected


@pytest.mark.parametrize(
    "chunk_size", [1, 6, 12, None], ids=["single", "partial", "full", "rerank"]
)
def test_search_breaks_cutoff_ties_by_document_id(chunk_size: int | None) -> None:
    class RetrievalAtTen(MockRetrievalTask):
        k_values = (10,)

    task = RetrievalAtTen()
    task.load_data()
    split = task.dataset["default"]["test"]
    ids = list("abcdefghijkl")
    # Identical text gives every document the same baseline embedding.
    split["corpus"] = Dataset.from_dict({"id": ids, "text": ["same"] * len(ids)})
    split["relevant_docs"] = {
        qid: dict.fromkeys(ids[2:], 1) for qid in split["queries"]["id"]
    }
    if chunk_size is None:
        split["top_ranked"] = {"q1": ids, "q2": ids[::-1]}

    model = mteb.get_model("mteb/baseline-random-encoder")
    if chunk_size is not None:
        model = SearchEncoderWrapper(model, corpus_chunk_size=chunk_size)
    result = mteb.evaluate(model, task, cache=None)[0]

    assert result.scores["test"][0]["recall_at_10"] == 1.0


def _run_retrieval(search_model, top_ranked=None) -> TimingStack:
    timer = TimingStack()
    evaluator = RetrievalEvaluator(
        corpus=CORPUS,
        queries=QUERIES,
        task_metadata=METADATA,
        hf_split="test",
        hf_subset="default",
        top_ranked=top_ranked,
        top_k=2,
        timer=timer,
    )
    evaluator(search_model, encode_kwargs=ENCODE_KWARGS)
    return timer


@pytest.mark.parametrize(
    ("search_model", "top_ranked", "expected_phases"),
    [
        (
            SearchEncoderWrapper(_DenseEncoder(), corpus_chunk_size=4),
            None,
            ["Encoding queries", "Searching corpus"],
        ),
        (
            SearchEncoderWrapper(_DenseEncoder(), corpus_chunk_size=4),
            TOP_RANKED,
            ["Encoding queries", "Encoding corpus", "Computing similarity"],
        ),
        (
            _MultiVectorWrapper(),
            None,
            ["Encoding queries", "Searching corpus"],
        ),
        (
            _MultiVectorWrapper(),
            TOP_RANKED,
            ["Encoding queries", "Encoding corpus", "Computing similarity"],
        ),
        (
            # The corpus is encoded in `index`, which the evaluator times itself
            SearchEncoderWrapper(_DenseEncoder(), index_backend=_InMemoryIndex()),
            None,
            ["Encoding corpus", "Encoding queries", "Computing similarity"],
        ),
        (
            # Other search models get the evaluator's own phases around `index` and `search`
            _PlainSearchModel(),
            None,
            ["Encoding corpus", "Encoding queries"],
        ),
    ],
    ids=[
        "dense-search",
        "dense-rerank",
        "multi-vector-search",
        "multi-vector-rerank",
        "dense-index-backend",
        "plain-search-protocol",
    ],
)
def test_search_phases(search_model, top_ranked, expected_phases):
    timer = _run_retrieval(search_model, top_ranked)

    assert [phase["name"] for phase in timer.phases] == expected_phases
    assert all(
        (phase["split"], phase["subset"]) == ("test", "default")
        for phase in timer.phases
    )


def test_full_corpus_search_logs_chunk_timings(caplog):
    # 10 documents in chunks of 4 -> 3 chunks, recorded as a single phase
    with caplog.at_level(logging.INFO, logger="mteb.models.search_wrappers"):
        timer = _run_retrieval(
            SearchEncoderWrapper(_DenseEncoder(), corpus_chunk_size=4)
        )

    assert [phase["name"] for phase in timer.phases].count("Searching corpus") == 1
    assert sum("Corpus chunk" in message for message in caplog.messages) == 3
    assert any("Searched 3 corpus chunk(s)" in message for message in caplog.messages)


def test_reused_wrapper_records_to_each_tasks_timer():
    wrapper = SearchEncoderWrapper(_DenseEncoder(), corpus_chunk_size=4)
    first_timer = _run_retrieval(wrapper)
    first_phases = list(first_timer.phases)

    second_timer = _run_retrieval(wrapper)

    assert first_timer.phases == first_phases
    assert [phase["name"] for phase in second_timer.phases] == [
        "Encoding queries",
        "Searching corpus",
    ]


@pytest.mark.parametrize(
    ("ignore_identical_ids", "skip_first_result", "extra"),
    [(True, False, 1), (False, True, 1), (True, True, 2)],
)
def test_search_extra_documents_for_dropped_results(
    tmp_path: Path, ignore_identical_ids, skip_first_result, extra
):
    searched_top_k = []

    class RecordingSearchWrapper(SearchEncoderWrapper):
        def search(self, *args: Any, top_k: int, **kwargs: Any):
            searched_top_k.append(top_k)
            return super().search(*args, top_k=top_k, **kwargs)

    model = RecordingSearchWrapper(mteb.get_model("mteb/baseline-random-encoder"))
    task = MockRetrievalTask()
    task.ignore_identical_ids = ignore_identical_ids
    task.skip_first_result = skip_first_result

    mteb.evaluate(
        model,
        task,
        overwrite_strategy="always",
        cache=ResultCache(tmp_path),
    )

    assert searched_top_k
    assert all(top_k == max(task.k_values) + extra for top_k in searched_top_k)


def test_classification_scores_break_ties_like_accuracy():
    """Tied top scores pick the same document as trec_eval's Recall@1 (descending document id)."""
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"10": 1}}
    results = {
        "q1": {"a": 0.5, "b": 0.5},
        "q2": {"b": 0.5, "a": 0.5},
        "q3": {"10": 0.5, "9": 0.5},
    }
    scores = calculate_retrieval_scores(results, qrels, [1])

    # only q2 is correct: "b" > "a" and "9" > "10"
    assert scores.recall["Recall@1"] == pytest.approx(1 / 3, abs=1e-4)
    assert scores.classification["recall_weighted"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("score", [-0.2, 0.0, 0.2])
def test_binary_ap_ranks_a_retrieved_class_above_a_missing_one(score: float):
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    results = {"q1": {"a": score}, "q2": {"b": score}}

    scores = calculate_retrieval_scores(results, qrels, [1])

    assert scores.classification["ap"] == 1.0
    assert scores.classification["ap_weighted"] == 1.0


def test_classification_scores_without_relevant_documents():
    assert classification_scores({"q": {"a": 0}}, {"q": {"a": 1.0}}) == {}


def test_classification_scores_skip_queries_that_were_not_searched():
    """Qrels of a query that is not in the task's queries (e.g. another language's query) are not scored."""
    # q2 is searched but has no results, so it still counts as wrong
    model = _FixedResultsSearch({"q1": {"d1": 1.0}, "q2": {}})
    model.mteb_model_meta = None
    scores = []
    for extra_qrels in ({}, {"unsearched": {"d1": 1}}):
        task = MockRetrievalTask()
        task.load_data()
        task.dataset["default"]["test"]["relevant_docs"].update(extra_qrels)
        scores.append(task.evaluate(model, encode_kwargs={})["default"])

    for key in ("f1", "precision", "recall", "ap"):
        assert scores[1][key] == scores[0][key]
        assert scores[1][f"{key}_weighted"] == scores[0][f"{key}_weighted"]
    assert scores[0]["recall_weighted"] == 0.5


def test_filter_queries_without_positives_drops_qrels_for_unsearched_queries():
    """A qrels entry for a query id outside this split's queries is dropped too."""
    from mteb.abstasks.retrieval import _filter_queries_without_positives

    queries = Dataset.from_dict({"id": ["q1", "q2"], "text": ["a", "b"]})
    relevant_docs = {
        "q1": {"d1": 1},
        "q2": {},  # no relevant docs
        "unsearched": {"d1": 1},  # not one of this split's queries
    }

    filtered_docs, filtered_queries = _filter_queries_without_positives(
        relevant_docs, queries
    )

    assert filtered_docs == {"q1": {"d1": 1}}
    assert filtered_queries["id"] == ["q1"]


class _FixedResultsSearch:
    """A custom search model that returns the given results."""

    def __init__(self, output: dict[str, dict[str, float]]) -> None:
        self.output = output

    def index(self, **kwargs: Any) -> None:
        pass

    def search(self, **kwargs: Any) -> dict[str, dict[str, float]]:
        return self.output


def test_custom_search_rejects_nan_before_saving_predictions():
    results = {"q0": {"d0": float("nan")}, "q1": {}, "q2": {}}
    with pytest.raises(ValueError, match="NaN.*q0"):
        _run_retrieval(_FixedResultsSearch(results))


def test_query_left_out_by_the_model_raises() -> None:
    """A query the model leaves out would otherwise drop out of every average."""
    queries = Dataset.from_dict({"id": ["q0", "q1"], "text": ["a", "b"]})
    evaluator = RetrievalEvaluator(
        corpus=None,
        queries=queries,
        task_metadata=TestRetrievalEvaluator.metadata,
        hf_split="test",
        hf_subset="default",
        top_k=10,
        timer=TimingStack(),
    )

    with pytest.raises(ValueError, match="1 of 2 queries have no entry"):
        evaluator(_FixedResultsSearch({"q0": {"d0": 1.0}}), encode_kwargs={})

    complete = {"q0": {"d0": 1.0}, "q1": {}}
    assert evaluator(_FixedResultsSearch(complete), encode_kwargs={}) == complete


def test_results_for_queries_that_were_not_searched_are_not_scored() -> None:
    task = MockRetrievalTask()
    task.load_data()
    task.dataset["default"]["test"]["relevant_docs"]["unsearched"] = {"d1": 1}
    # Both searched queries rank their relevant document first.
    model = _FixedResultsSearch(
        {"q1": {"d1": 1.0}, "q2": {"d2": 1.0}, "unsearched": {"d2": 1.0}}
    )
    model.mteb_model_meta = None

    scores = task.evaluate(model, encode_kwargs={})["default"]

    assert scores["ndcg_at_1"] == 1.0
    assert scores["mrr_at_1"] == 1.0


def test_corpus_dataloader_handles_none_titles() -> None:
    """Corpus rows with None titles must not crash mapping or batch collation."""
    from mteb._create_dataloaders import _retrieval_texts, create_dataloader
    from mteb.types import PromptType

    corpus = Dataset.from_dict(
        {
            "id": ["d1", "d2", "d3"],
            "title": ["First Title", None, ""],
            "text": ["body one", "body two", "body three"],
        }
    )

    assert _retrieval_texts(corpus, PromptType.document) == [
        "First Title body one",
        "body two",
        "body three",
    ]

    loader = create_dataloader(
        corpus,
        task_metadata=TestRetrievalEvaluator.metadata,
        prompt_type=PromptType.document,
        batch_size=3,
    )
    (batch,) = list(loader)
    assert batch["id"] == ["d1", "d2", "d3"]
    assert batch["title"] == ["First Title", "", ""]
    assert batch["text"] == ["First Title body one", "body two", "body three"]
    assert batch["body"] == ["body one", "body two", "body three"]


def test_corpus_dataloader_all_none_titles_and_missing_title_column() -> None:
    """All-None title columns normalize to empty strings; absent title columns stay absent."""
    from mteb._create_dataloaders import create_dataloader
    from mteb.types import PromptType

    all_none = Dataset.from_dict(
        {"id": ["d1", "d2"], "title": [None, None], "text": ["body one", "body two"]}
    )
    (batch,) = list(
        create_dataloader(
            all_none,
            task_metadata=TestRetrievalEvaluator.metadata,
            prompt_type=PromptType.document,
            batch_size=2,
        )
    )
    assert batch["title"] == ["", ""]
    assert batch["text"] == ["body one", "body two"]

    no_title = Dataset.from_dict({"id": ["d1"], "text": ["body one"]})
    (batch_no_title,) = list(
        create_dataloader(
            no_title,
            task_metadata=TestRetrievalEvaluator.metadata,
            prompt_type=PromptType.document,
            batch_size=1,
        )
    )
    assert "title" not in batch_no_title
    assert batch_no_title["text"] == ["body one"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hi", ["hi Find", "hi", "hi"]),
        (
            [{"role": "user", "content": "hi"}],
            ["Find user: hi", "user: hi", "user: hi"],
        ),
    ],
)
def test_query_instructions(text, expected) -> None:
    from mteb._create_dataloaders import _retrieval_texts, create_dataloader
    from mteb.types import PromptType

    queries = Dataset.from_dict({"text": [text] * 3, "instruction": ["Find", None, ""]})
    (batch,) = create_dataloader(
        queries,
        task_metadata=TestRetrievalEvaluator.metadata,
        prompt_type=PromptType.query,
    )
    assert batch["instruction"] == ["Find", "", ""]
    assert batch["text"] == _retrieval_texts(queries, PromptType.query) == expected


def test_empty_queries_and_invalid_conversations() -> None:
    from mteb._create_dataloaders import _prepare_dataset
    from mteb.types import PromptType

    metadata = TestRetrievalEvaluator.metadata
    empty = Dataset.from_dict({"text": []})
    assert len(_prepare_dataset(empty, metadata, PromptType.query)) == 0

    for text in ([], {"role": "user", "content": "hi"}):
        queries = Dataset.from_dict({"text": [text]})
        with pytest.raises(ValueError, match="Conversations must be a list"):
            _prepare_dataset(queries, metadata, PromptType.query)


def test_image_conversion() -> None:
    import numpy as np

    from mteb._create_dataloaders import _transform_image_to_rgb
    from mteb.mocks.mock_tasks.create_mock_samples import create_mock_images

    (image,) = create_mock_images(np.random.default_rng(42), n=1)
    assert _transform_image_to_rgb(image).mode == "RGB"
    tensor = torch.zeros(1, 2, 2)
    assert _transform_image_to_rgb(tensor) is tensor


@pytest.mark.parametrize("top_ranked", [None, TOP_RANKED])
def test_encoder_rejects_nan_before_top_k(top_ranked):
    class NanEncoder(_DenseEncoder):
        def similarity(self, embeddings1, embeddings2):
            scores = super().similarity(embeddings1, embeddings2)
            scores[0, -1] = torch.nan
            return scores

    with pytest.raises(ValueError, match="NaN"):
        _run_retrieval(SearchEncoderWrapper(NanEncoder()), top_ranked)


def test_cross_encoder_rejects_nan_before_top_k():
    class NanCrossEncoder:
        mteb_model_meta = None

        def predict(self, **kwargs: Any):
            return torch.tensor([1.0, 0.5, torch.nan] * len(QUERIES))

    with pytest.raises(ValueError, match="NaN"):
        _run_retrieval(SearchCrossEncoderWrapper(NanCrossEncoder()), TOP_RANKED)


@pytest.mark.parametrize("order", ["abcd", "abdc"])
def test_retrieval_metrics_reject_nan_regardless_of_order(order):
    scores = {"a": 3.0, "b": 1.0, "c": float("nan"), "d": 2.0}
    results = {"q": {doc: scores[doc] for doc in order}}
    with pytest.raises(ValueError, match="NaN"):
        calculate_retrieval_scores(results, {"q": {"a": 1}}, [1])


_STDERR_QRELS = {"q1": {"d1": 1, "d3": 1}, "q2": {"d2": 1}, "q3": {"d4": 1}}
_STDERR_RESULTS = {
    "q1": {"d1": 0.9, "d2": 0.8, "d3": 0.3},
    "q2": {"d1": 0.7, "d2": 0.6, "d4": 0.1},
    "q3": {"d1": 0.5, "d2": 0.4, "d3": 0.2},
}


@pytest.mark.parametrize(
    "metric",
    [
        "ndcg_at_3",
        "map_at_5",
        "recall_at_3",
        "precision_at_3",
        "hit_rate_at_3",
        "accuracy",
        "mrr_at_1",
        "mrr_at_5",
    ],
)
def test_per_query_scores_average_to_the_score(metric):
    evaluation = calculate_retrieval_scores(_STDERR_RESULTS, _STDERR_QRELS, [1, 3, 5])
    score_dict = make_score_dict(
        ndcg=evaluation.ndcg,
        _map=evaluation.map,
        recall=evaluation.recall,
        precision=evaluation.precision,
        mrr=evaluation.mrr,
        naucs=evaluation.naucs,
        naucs_mrr=evaluation.naucs_mrr,
        hit_rate=evaluation.hit_rate,
        task_scores={},
        classification=evaluation.classification,
    )

    values = per_query_scores(
        metric, evaluation.all_scores, _STDERR_QRELS, _STDERR_RESULTS
    )

    assert len(values) == len(_STDERR_QRELS)
    assert sum(values) / len(values) == pytest.approx(score_dict[metric], abs=TOL)


@pytest.mark.parametrize("metric", ["nauc_ndcg_at_3_max", "p-MRR", "ndcg_at_7"])
def test_per_query_scores_empty_without_per_query_values(metric):
    evaluation = calculate_retrieval_scores(_STDERR_RESULTS, _STDERR_QRELS, [1, 3, 5])

    values = per_query_scores(
        metric, evaluation.all_scores, _STDERR_QRELS, _STDERR_RESULTS
    )

    assert values == []


def _mock_task_with_main_score(main_score: str) -> MockRetrievalTask:
    task = MockRetrievalTask()
    task.metadata = task.metadata.model_copy(update={"main_score": main_score})
    return task


def test_main_score_stderr_of_the_main_score():
    task = _mock_task_with_main_score("ndcg_at_10")
    evaluation = calculate_retrieval_scores(
        _STDERR_RESULTS, _STDERR_QRELS, [1, 3, 5, 10]
    )
    ndcg_at_10 = [scores["ndcg_cut_10"] for scores in evaluation.all_scores.values()]

    stderr = task._main_score_stderr(
        evaluation.all_scores, _STDERR_QRELS, _STDERR_RESULTS, {"extra": 1.0}
    )

    assert stderr == {"ndcg_at_10_stderr": pytest.approx(sem(ndcg_at_10))}


@pytest.mark.parametrize(
    ("main_score", "task_scores", "qrels"),
    [
        ("nauc_ndcg_at_3_max", {}, _STDERR_QRELS),
        ("ndcg_at_3", {"ndcg_at_3": 0.1}, _STDERR_QRELS),
        ("ndcg_at_3", {}, {"q1": _STDERR_QRELS["q1"]}),
    ],
    ids=["no-per-query-values", "set-by-task-scores", "one-query"],
)
def test_main_score_stderr_skipped(main_score, task_scores, qrels, caplog):
    task = _mock_task_with_main_score(main_score)
    results = {query_id: _STDERR_RESULTS[query_id] for query_id in qrels}
    evaluation = calculate_retrieval_scores(results, qrels, [1, 3, 5])

    with caplog.at_level(logging.WARNING):
        stderr = task._main_score_stderr(
            evaluation.all_scores, qrels, results, task_scores
        )

    assert stderr == {}
    assert f"no standard error for {main_score}" in caplog.text


@pytest.mark.parametrize(
    ("main_score", "task_scores", "expected_new_keys"),
    [
        ("ndcg_at_10", {}, {"ndcg_at_10_stderr"}),
        ("mrr_at_10", {}, {"mrr_at_10_stderr"}),
        ("ndcg_at_10", {"ndcg_at_10": 0.5}, set()),
    ],
    ids=["ndcg", "mrr", "set-by-task-scores"],
)
def test_main_score_stderr_through_evaluate(main_score, task_scores, expected_new_keys):
    class Task(MockRetrievalTask):
        metadata = _mock_task_with_main_score(main_score).metadata

        def task_specific_scores(self, *args: Any, **kwargs: Any) -> dict[str, float]:
            return {"extra": 1.0, **task_scores}

    model = mteb.get_model("mteb/baseline-random-encoder")
    default = mteb.evaluate(model, Task(), cache=None)[0]
    task = Task()
    task.main_score_stderr = True

    result = mteb.evaluate(model, task, cache=None)[0]

    for split, subsets in result.scores.items():
        for scores, default_scores in zip(subsets, default.scores[split], strict=True):
            assert set(scores) - set(default_scores) == expected_new_keys
            assert {key: scores[key] for key in default_scores} == default_scores
            assert all(scores[key] > 0 for key in expected_new_keys)
