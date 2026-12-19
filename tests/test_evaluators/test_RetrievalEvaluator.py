import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset

import mteb
from mteb._evaluators import RetrievalEvaluator
from mteb._evaluators.retrieval_metrics import (
    calculate_retrieval_scores,
    classification_scores,
)
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.mocks.mock_tasks.retrieval import general_args
from mteb.models.search_wrappers import SearchEncoderWrapper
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


@pytest.mark.parametrize("chunk_size", [1, 3, 4])
def test_retrieval_scores_with_ties_across_chunks(chunk_size: int) -> None:
    class RetrievalAtOne(MockRetrievalTask):
        k_values = (1,)
        metadata = MockRetrievalTask.metadata.model_copy(
            update={"main_score": "ndcg_at_1"}
        )

    class TiedEncoder(_DenseEncoder):
        def encode(self, inputs, **kwargs: Any) -> torch.Tensor:
            return torch.ones(len(inputs.dataset), 1)

    task = RetrievalAtOne()
    task.load_data()
    split = task.dataset["default"]["test"]
    split["queries"] = split["queries"].select([0])
    split["relevant_docs"] = {"q1": {"z": 1}}
    model = SearchEncoderWrapper(TiedEncoder(), corpus_chunk_size=chunk_size)

    # Rotate the winning ID through every position. The indices returned for
    # equal scores can differ between devices and library versions.
    for order in ("abcz", "bcza", "czab", "zabc"):
        split["corpus"] = Dataset.from_dict({"id": list(order), "text": list(order)})
        scores = task.evaluate(model, encode_kwargs=ENCODE_KWARGS)["default"]
        assert scores["ndcg_at_1"] == scores["recall_at_1"] == scores["mrr_at_1"] == 1.0


@pytest.mark.parametrize("top_k", [0, 1, 3, 10])
@pytest.mark.parametrize("rerank", [False, True], ids=["corpus", "rerank"])
@pytest.mark.parametrize("multi_vector", [False, True], ids=["dense", "multi-vector"])
def test_search_breaks_cutoff_ties_by_document_id(
    top_k: int, rerank: bool, multi_vector: bool
) -> None:
    # The first query has a tie at a negative score. The second has a strict
    # ordering that would collapse in float32. The third ties at zero.
    documents = {
        "a": (2.0, 0.0, 0.0),
        "10": (-1.0, 1.0 + 2**-30, 0.0),
        "2": (-1.0, 1.0, 0.0),
        "0": (-1.0, 3.0, 0.0),
        "é": (-1.0, 2.0, 0.0),
        "Ω": (-2.0, 4.0, 0.0),
    }
    queries = {"q1": (1, 0, 0), "q2": (0, 1, 0), "q3": (0, 0, 1)}
    vectors = documents | queries

    def encode(inputs) -> torch.Tensor:
        return torch.tensor(
            [vectors[text] for batch in inputs for text in batch["text"]],
            dtype=torch.float64,
        )

    class Dense(_DenseEncoder):
        def encode(self, inputs, **kwargs: Any) -> torch.Tensor:
            return encode(inputs)

        def similarity(self, embeddings1, embeddings2) -> torch.Tensor:
            return embeddings1 @ embeddings2.T

    class MultiVector(_MultiVectorWrapper):
        corpus_chunk_size = len(documents)

        def _encode(self, inputs, **kwargs: Any) -> list[torch.Tensor]:
            return [vector.unsqueeze(0) for vector in encode(inputs)]

    candidates = {
        "q1": ["é", "10", "a", "2", "0"],
        "q2": ["10", "2", "0", "Ω"],
        "q3": ["a", "Ω", "é", "10"],
    }
    evaluator = RetrievalEvaluator(
        corpus=Dataset.from_dict({"id": list(documents), "text": list(documents)}),
        queries=Dataset.from_dict({"id": list(queries), "text": list(queries)}),
        task_metadata=METADATA,
        hf_split="test",
        hf_subset="default",
        top_k=top_k,
        top_ranked=candidates if rerank else None,
        timer=TimingStack(),
    )
    model = MultiVector() if multi_vector else SearchEncoderWrapper(Dense())
    results = evaluator(model, encode_kwargs=ENCODE_KWARGS)

    for column, qid in enumerate(queries):
        ids = candidates[qid] if rerank else list(documents)
        ranked = sorted(((documents[doc][column], doc) for doc in ids), reverse=True)
        assert results[qid] == {doc: score for score, doc in ranked[:top_k]}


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
