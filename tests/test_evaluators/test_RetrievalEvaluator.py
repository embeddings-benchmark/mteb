import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset

import mteb
from mteb._evaluators import RetrievalEvaluator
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


class _SkipsQ1:
    """A custom search model that returns nothing at all for q1."""

    def __init__(self) -> None:
        self.output = {"q0": {"d0": 1.0, "x": 0.5}}

    def index(self, **kwargs: Any) -> None:
        pass

    def search(self, **kwargs: Any) -> dict[str, dict[str, float]]:
        return self.output


def test_query_left_out_by_the_model_scores_like_an_empty_ranking(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A query the model leaves out must not drop out of the averages.

    pytrec_eval averages only over queries in the run, so before this the run below
    scored NDCG@10 1.0 (q1 ignored) while returning {} for q1 scored 0.5.
    """
    queries = Dataset.from_dict({"id": ["q0", "q1"], "text": ["a", "b"]})
    qrels = {"q0": {"d0": 1}, "q1": {"d1": 1}}
    evaluator = RetrievalEvaluator(
        corpus=None,
        queries=queries,
        task_metadata=TestRetrievalEvaluator.metadata,
        hf_split="test",
        hf_subset="default",
        top_k=10,
        timer=TimingStack(),
    )
    model = _SkipsQ1()

    with caplog.at_level(logging.WARNING):
        results = evaluator(model, encode_kwargs={})
    assert results == {"q0": {"d0": 1.0, "x": 0.5}, "q1": {}}
    assert "1 of 2 queries have no results" in caplog.text
    assert model.output == {"q0": {"d0": 1.0, "x": 0.5}}  # model's dict not mutated

    scores = evaluator.evaluate(qrels, results, [1, 10])
    assert scores.ndcg["NDCG@10"] == 0.5
    assert scores.mrr["MRR@10"] == 0.5

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        evaluator._add_missing_queries({"q0": {}, "q1": {}})
    assert "have no results" not in caplog.text
