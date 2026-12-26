from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytrec_eval
from packaging.version import Version
from sklearn import metrics as sk_metrics
from sklearn.metrics import auc

from mteb._ranking import check_scores, rank_documents
from mteb.types import RetrievalEvaluationResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from mteb.types import RelevantDocumentsType

logger = logging.getLogger(__name__)

# Default abstention rates for the nAUC computation: 0.0, 0.1, ..., 0.9
_DEFAULT_ABSTENTION_RATES = np.linspace(0, 1, 11)[:-1]


def _top_hits_per_query(
    results: Mapping[str, Mapping[str, float]], k_max: int
) -> dict[str, list[tuple[str, float]]]:
    return {
        query_id: rank_documents(doc_scores.items(), k_max)
        for query_id, doc_scores in results.items()
    }


def mrr(
    qrels: RelevantDocumentsType,
    results: Mapping[str, Mapping[str, float]],
    k_values: Sequence[int],
) -> dict[str, list[float]]:
    mrr_metrics = defaultdict(list)

    k_max = max(k_values)
    top_hits = _top_hits_per_query(results, k_max)

    for query_id in top_hits:
        query_relevant_docs = {
            doc_id for doc_id in qrels[query_id] if qrels[query_id][doc_id] > 0
        }
        for k in k_values:
            rr = 0.0
            for rank, hit in enumerate(top_hits[query_id][0:k]):
                if hit[0] in query_relevant_docs:
                    rr = 1.0 / (rank + 1)
                    break
            mrr_metrics[f"MRR@{k}"].append(rr)
    return mrr_metrics


def recall_cap(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    k_values: Sequence[int],
) -> dict[str, list[float | None]]:
    capped_recall: dict[str, list[float | None]] = defaultdict(list)

    k_max = max(k_values)
    top_hits_by_query = _top_hits_per_query(results, k_max)

    for query_id, top_hits in top_hits_by_query.items():
        query_relevant_docs = [
            doc_id for doc_id in qrels[query_id] if qrels[query_id][doc_id] > 0
        ]
        for k in k_values:
            retrieved_docs = [
                row[0] for row in top_hits[0:k] if qrels[query_id].get(row[0], 0) > 0
            ]
            denominator = min(len(query_relevant_docs), k)
            if denominator == 0:
                capped_recall[f"R_cap_at_{k}"].append(None)
                continue
            capped_recall[f"R_cap_at_{k}"].append(len(retrieved_docs) / denominator)
    return capped_recall


def hole(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    k_values: Sequence[int],
) -> dict[str, list[float]]:
    hole = defaultdict(list)

    annotated_corpus = set()
    for _, docs in qrels.items():
        for doc_id in docs:
            annotated_corpus.add(doc_id)

    k_max = max(k_values)
    top_hits_by_query = _top_hits_per_query(results, k_max)

    for top_hits in top_hits_by_query.values():
        for k in k_values:
            hole_docs = [
                row[0] for row in top_hits[0:k] if row[0] not in annotated_corpus
            ]
            hole[f"Hole_at_{k}"].append(len(hole_docs) / k)
    return hole


def top_k_accuracy(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    k_values: Sequence[int],
) -> dict[str, list[float]]:
    top_k_acc = defaultdict(list)

    k_max = max(k_values)
    top_hits = {
        query_id: [item[0] for item in hits]
        for query_id, hits in _top_hits_per_query(results, k_max).items()
    }

    for query_id in top_hits:
        query_relevant_docs = {
            doc_id for doc_id in qrels[query_id] if qrels[query_id][doc_id] > 0
        }
        for k in k_values:
            for relevant_doc_id in query_relevant_docs:
                if relevant_doc_id in top_hits[query_id][0:k]:
                    top_k_acc[f"Accuracy@{k}"].append(1.0)
                    break
    return top_k_acc


def get_rank_from_dict(
    dict_of_results: dict[str, float], doc_id: str
) -> tuple[int, float]:
    for i, (cur_doc_id, score) in enumerate(rank_documents(dict_of_results.items())):
        if cur_doc_id == doc_id:
            return i + 1, score

    return len(dict_of_results) + 1, 0


def calculate_pmrr(
    original_run: dict[str, dict[str, float]],
    new_run: dict[str, dict[str, float]],
    changed_qrels: dict[str, list[str]],
) -> float:
    changes = []
    for qid, cur_changed_qrels in changed_qrels.items():
        if qid + "-og" not in original_run or qid + "-changed" not in new_run:
            logger.warning(f"Query {qid} not found in the runs for calculating p-MRR")
            continue
        original_qid_run = original_run[qid + "-og"]
        new_qid_run = new_run[qid + "-changed"]
        for changed_doc in cur_changed_qrels:
            original_rank, original_score = get_rank_from_dict(
                original_qid_run, changed_doc
            )
            new_rank, new_score = get_rank_from_dict(new_qid_run, changed_doc)
            change = int(original_rank - new_rank)
            changes.append(
                {
                    "qid": qid,
                    "doc_id": changed_doc,
                    "change": change,
                    "relevance": 0,
                    "og_rank": original_rank,
                    "new_rank": new_rank,
                    "og_score": original_score,
                    "new_score": new_score,
                }
            )

    # we now have a DF of [qid, doc_id, change] to run our calculations with
    changes_df = pd.DataFrame(changes)
    changes_df["p-MRR"] = changes_df.apply(lambda x: rank_score(x), axis=1)  # noqa: PLW0108
    qid_wise = changes_df.groupby("qid").agg({"p-MRR": "mean"})
    return qid_wise["p-MRR"].mean()


def evaluate_p_mrr_change(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    changed_qrels: dict[str, list[str]],
    k_values: Sequence[int],
) -> dict[str, float | dict[str, float]]:
    """Computes the scores needed for FollowIR datasets.

    Including p-MRR (measuring change in instruction) and details about the original instruction run and changed instruction run. Used by IntructionRetrieval/Reranking tasks.

    Args:
        qrels: Ground truth relevance judgments for the queries
        results: Predicted relevance scores for the queries
        changed_qrels: A mapping from query IDs (without -og or -changed) to a list of document IDs that have changed relevance
        k_values: The k values for which to compute the scores

    Returns:
        A dictionary with the scores, including "p-MRR", "og" and "changed" keys.
    """
    followir_scores: dict[str, float | dict[str, float]] = {}

    qrels_sep = {
        "og": {k: v for k, v in qrels.items() if k.endswith("-og")},
        "changed": {k: v for k, v in qrels.items() if not k.endswith("-og")},
    }

    original_run = {}
    new_run = {}
    # make original run from the results file with all "-og" items only and vice versa
    for qid, docs in results.items():
        if qid.endswith("-og"):
            original_run[qid] = docs
        else:
            new_run[qid] = docs

    p_mrr = calculate_pmrr(original_run, new_run, changed_qrels)
    followir_scores["p-MRR"] = p_mrr

    # unfortunately, have to re-compute scores here to get only og and changed scores
    for name, group in [("og", original_run), ("changed", new_run)]:
        (
            scores,
            ndcg,
            _map,
            recall,
            precision,
            naucs,
            avg_mrr,
            naucs_mrr,
            hit_rate,
            classification,
        ) = calculate_retrieval_scores(group, qrels_sep[name], k_values)
        # add these to the followir_scores with name prefix
        followir_scores[name] = make_score_dict(
            ndcg=ndcg,
            _map=_map,
            recall=recall,
            precision=precision,
            naucs=naucs,
            mrr=avg_mrr,
            naucs_mrr=naucs_mrr,
            hit_rate=hit_rate,
            task_scores={},
            classification=classification,
        )

    return followir_scores


def rank_score(x: dict[str, float]) -> float:
    if x["og_rank"] >= x["new_rank"]:
        return ((1 / x["og_rank"]) / (1 / x["new_rank"])) - 1
    return 1 - ((1 / x["new_rank"]) / (1 / x["og_rank"]))


def confidence_scores(sim_scores: list[float]) -> dict[str, float]:
    """Computes confidence scores for a single instance = (query, positives, negatives)

    Args:
        sim_scores: Query-documents similarity scores with length `num_pos+num_neg`

    Returns:
        conf_scores:
            - `max`: Maximum similarity score
            - `std`: Standard deviation of similarity scores
            - `diff1`: Difference between highest and second highest similarity scores
    """
    if not sim_scores:
        return {"max": 0.0, "std": 0.0, "diff1": 0.0}

    check_scores(sim_scores)
    sim_scores_sorted = sorted(sim_scores)[::-1]

    cs_max = sim_scores_sorted[0]
    cs_std = float(np.std(sim_scores))
    cs_diff1 = 0.0
    if len(sim_scores) > 1:
        cs_diff1 = sim_scores_sorted[0] - sim_scores_sorted[1]
    elif len(sim_scores) == 1:
        cs_diff1 = 0.0

    conf_scores = {"max": cs_max, "std": cs_std, "diff1": cs_diff1}
    return conf_scores


def nauc(
    conf_scores: NDArray[np.floating],
    metrics: NDArray[np.floating],
    abstention_rates: NDArray[np.floating] = _DEFAULT_ABSTENTION_RATES,
) -> float:
    """Computes normalized Area Under the Curve (nAUC) on a set of evaluated instances as presented in the paper https://arxiv.org/abs/2402.12997

    1. Computes the raw abstention curve, i.e., the average evaluation metric at different abstention rates determined by the confidence scores
    2. Computes the oracle abstention curve, i.e., the best theoretical abstention curve (e.g.: at a 10% abstention rate, the oracle abstains on the bottom-10% instances with regard to the evaluation metric)
    3. Computes the flat abstention curve, i.e., the one remains flat for all abstention rates (ineffective abstention)
    4. Computes the area under the three curves
    5. Finally scales the raw AUC between the oracle and the flat AUCs to get normalized AUC

    Args:
        conf_scores: Instance confidence scores used for abstention thresholding, with shape `(num_test_instances,)`
        metrics: Metric evaluations at instance-level (e.g.: average precision, NDCG...), with shape `(num_test_instances,)`
        abstention_rates: Target rates for the computation of the abstention curve

    Returns:
        abst_nauc: Normalized area under the abstention curve (upper-bounded by 1)
    """

    def abstention_curve(
        conf_scores: NDArray[np.floating],
        metrics: NDArray[np.floating],
        abstention_rates: NDArray[np.floating] = _DEFAULT_ABSTENTION_RATES,
    ) -> NDArray[np.floating]:
        """Computes the raw abstention curve for a given set of evaluated instances and corresponding confidence scores

        Args:
            conf_scores: Instance confidence scores used for abstention thresholding, with shape `(num_test_instances,)`
            metrics: Metric evaluations at instance-level (e.g.: average precision, NDCG...), with shape `(num_test_instances,)`
            abstention_rates: Target rates for the computation of the abstention curve

        Returns:
            abst_curve: Abstention curve of length `len(abstention_rates)`
        """
        # argsort stable=True is default in numpy >2.0.0
        if Version(np.__version__) < Version("2.0.0"):
            conf_scores_argsort = np.argsort(conf_scores)
        else:
            conf_scores_argsort = np.argsort(conf_scores, stable=True)
        if conf_scores.size == 0:
            return np.full(len(abstention_rates), np.nan)
        # A cutoff can land inside a group of equal confidence scores, and which member
        # is retained then depends on the input order. Use each tied group's mean metric
        # instead: the expected retained score under random tie-breaking (#5613).
        sorted_conf = conf_scores[conf_scores_argsort]
        sorted_metrics = metrics[conf_scores_argsort]
        group_start = np.flatnonzero(np.r_[True, sorted_conf[1:] != sorted_conf[:-1]])
        group_size = np.diff(np.r_[group_start, len(sorted_conf)])
        group_mean = np.add.reduceat(sorted_metrics, group_start) / group_size
        sorted_metrics = np.repeat(group_mean, group_size)
        abst_curve = np.zeros(len(abstention_rates))

        for i, rate in enumerate(abstention_rates):
            num_instances_abst = min(
                round(rate * conf_scores_argsort.shape[0]), len(conf_scores) - 1
            )
            abst_curve[i] = sorted_metrics[num_instances_abst:].mean()

        return abst_curve

    if (
        metrics.size == 0
        or np.isnan(conf_scores).any()
        or np.isnan(metrics).any()
        or np.all(metrics == metrics[0])
    ):
        return np.nan

    abst_curve = abstention_curve(conf_scores, metrics, abstention_rates)
    or_curve = abstention_curve(metrics, metrics, abstention_rates)
    abst_auc = auc(abstention_rates, abst_curve)
    or_auc = auc(abstention_rates, or_curve)
    flat_auc = metrics.mean() * (abstention_rates[-1] - abstention_rates[0])

    # The two areas are summed in different orders, so equal values can differ by rounding.
    if np.isclose(or_auc, flat_auc, rtol=1e-12, atol=0):
        abst_nauc = np.nan
    else:
        abst_nauc = (abst_auc - flat_auc) / (or_auc - flat_auc)

    return abst_nauc


def paired_accuracy(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    scores: dict[str, dict[str, float]],
) -> float:
    """Computes the paired accuracy.

    This means both queries for an instance have to be correct for it to count.
    This is because models will prefer one passage all the time, giving it 50% automatically unless we correct for this.
    For more details, see https://arxiv.org/abs/2305.07614

    Args:
        qrels: Ground truth relevance judgments for the queries
        results: Predicted relevance scores for the queries
        scores: The scores for the queries, to extract top_1 recall for each query

    Returns:
        The paired accuracy score
    """
    # group the queries by the query id
    query_keys = set()
    for key in qrels:
        query_keys.add(key.split("_")[0])

    paired_scores = []
    for key in query_keys:
        # get recall_at_1 for both q1 and q2
        q1_recall_at_1 = scores[f"{key}_q1"]["recall_1"]
        q2_recall_at_1 = scores[f"{key}_q2"]["recall_1"]

        # the score is 1 if both are 1, 0 otherwise
        paired_scores.append(1 if q1_recall_at_1 == 1 and q2_recall_at_1 == 1 else 0)

    return sum(paired_scores) / len(paired_scores)


def robustness_at_10(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    scores: dict[str, dict[str, float]],
) -> float:
    """Computes the robustness at 10. This computes the lowest ndcg@10 over all instructions. Taken from https://arxiv.org/abs/2402.14334

    Args:
        qrels: Ground truth relevance judgments for the queries
        results: Predicted relevance scores for the queries
        scores: The scores for the queries, to extract ndcg@10 for each query

    Returns:
        The robustness at 10 score
    """
    query_keys = defaultdict(list)
    for key in qrels:
        query_keys[key.split("_")[0]].append(key)

    robustness_scores = []
    for _, keys in query_keys.items():
        # get the ndcg@10 for each query
        current_scores = []
        for key in keys:
            current_scores.append(scores[key]["ndcg_cut_10"])

        # get the lowest ndcg@10
        robustness_scores.append(min(current_scores))

    return sum(robustness_scores) / len(robustness_scores)


def make_score_dict(  # noqa: PLR0913
    *,
    ndcg: dict[str, float],
    _map: dict[str, float],
    recall: dict[str, float],
    precision: dict[str, float],
    mrr: dict[str, float],
    naucs: dict[str, float],
    naucs_mrr: dict[str, float],
    hit_rate: dict[str, float],
    task_scores: dict[str, float],
    classification: dict[str, float],
    previous_results_model_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        **{f"ndcg_at_{k.split('@')[1]}": v for (k, v) in ndcg.items()},
        **{f"map_at_{k.split('@')[1]}": v for (k, v) in _map.items()},
        **{f"recall_at_{k.split('@')[1]}": v for (k, v) in recall.items()},
        # For MTEB multichoice tasks, we report recall@1 as the main metric.
        # This follows how MTEB implements these tasks, and recall@1 here is equivalent to accuracy.
        **({"accuracy": recall["Recall@1"]} if "Recall@1" in recall else {}),
        **{f"precision_at_{k.split('@')[1]}": v for (k, v) in precision.items()},
        **{f"mrr_at_{k.split('@')[1]}": v for (k, v) in mrr.items()},
        **{
            k.replace("@", "_at_").replace("_P", "_precision").lower(): v
            for k, v in naucs.items()
        },
        **{
            k.replace("@", "_at_").replace("_P", "_precision").lower(): v
            for k, v in naucs_mrr.items()
        },
        **{f"hit_rate_at_{k.split('@')[1]}": v for k, v in hit_rate.items()},
        **classification,
        **task_scores,
        **(
            {"previous_results_model_meta": previous_results_model_meta}
            if previous_results_model_meta
            else {}
        ),
    }


# Score names from `make_score_dict` that average a pytrec_eval measure over queries,
# mapped to the name of that measure.
_PER_QUERY_MEASURES = {
    "ndcg_at_": "ndcg_cut_",
    "map_at_": "map_cut_",
    "recall_at_": "recall_",
    "precision_at_": "P_",
    "hit_rate_at_": "success_",
}


def per_query_scores(
    metric: str,
    all_scores: Mapping[str, Mapping[str, float]],
    qrels: RelevantDocumentsType,
    results: Mapping[str, Mapping[str, float]],
) -> list[float]:
    """Per-query values whose mean is `metric`, a score name from `make_score_dict`.

    Args:
        metric: A score name, such as "ndcg_at_10".
        all_scores: Per-query scores from `calculate_retrieval_scores`.
        qrels: Ground truth relevance judgments for the queries.
        results: The results the scores were computed from.

    Returns:
        One value per query, or an empty list for a score without per-query values, such as nAUC.
    """
    if metric == "accuracy":
        metric = "recall_at_1"
    if metric.startswith("mrr_at_"):
        k = int(metric.removeprefix("mrr_at_"))
        # `results` must hold the queries the scores came from, as RetrievalEvaluator.evaluate
        # leaves them after filtering in place
        return mrr(qrels, results, [k])[f"MRR@{k}"]
    for prefix, measure in _PER_QUERY_MEASURES.items():
        if metric.startswith(prefix):
            key = measure + metric.removeprefix(prefix)
            return [scores[key] for scores in all_scores.values() if key in scores]
    return []


def parse_metrics_from_scores(
    scores: dict[str, dict[str, float]], k_values: Sequence[int]
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, float],
]:
    all_ndcgs, all_aps, all_recalls, all_precisions, all_hit_rate = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )

    for query_id in scores:
        for k in k_values:
            all_ndcgs[f"NDCG@{k}"].append(scores[query_id]["ndcg_cut_" + str(k)])
            all_aps[f"MAP@{k}"].append(scores[query_id]["map_cut_" + str(k)])
            all_recalls[f"Recall@{k}"].append(scores[query_id]["recall_" + str(k)])
            all_precisions[f"P@{k}"].append(scores[query_id]["P_" + str(k)])
            all_hit_rate[f"HitRate@{k}"].append(scores[query_id]["success_" + str(k)])

    ndcg, _map, recall, precision, hit_rate = {}, {}, {}, {}, {}

    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(sum(all_ndcgs[f"NDCG@{k}"]) / len(scores), 5)
        _map[f"MAP@{k}"] = round(sum(all_aps[f"MAP@{k}"]) / len(scores), 5)
        recall[f"Recall@{k}"] = round(sum(all_recalls[f"Recall@{k}"]) / len(scores), 5)
        precision[f"P@{k}"] = round(sum(all_precisions[f"P@{k}"]) / len(scores), 5)
        hit_rate[f"HitRate@{k}"] = round(
            sum(all_hit_rate[f"HitRate@{k}"]) / len(scores), 5
        )

    return (
        ndcg,
        _map,
        recall,
        precision,
        all_ndcgs,
        all_aps,
        all_recalls,
        all_precisions,
        hit_rate,
    )


def max_over_subqueries(
    qrels: RelevantDocumentsType,
    results: dict[str, dict[str, float]],
    k_values: Sequence[int],
) -> dict[str, float]:
    """Computes the max over subqueries scores when merging.

    Args:
        qrels: Ground truth relevance judgments for the queries
        results: Predicted relevance scores for the queries
        k_values: The k values for which to compute the scores

    Returns:
        A dictionary with the scores, prefixed with "max_over_subqueries_"
    """
    query_keys = defaultdict(list)
    for key in qrels:
        query_keys["_".join(key.split("_")[:-1])].append(key)

    new_results = {}
    new_qrels = {}
    for query_id_base, query_ids in query_keys.items():
        doc_scores = defaultdict(float)
        for query_id_full in query_ids:
            for doc_id, score in results[query_id_full].items():
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = score
                else:
                    doc_scores[doc_id] = max(score, doc_scores[doc_id])

        new_results[query_id_base] = doc_scores
        new_qrels[query_id_base] = qrels[query_ids[-1]]  # all the same

    # now we have the new results, we can compute the scores
    (
        _,
        ndcg,
        _map,
        recall,
        precision,
        naucs,
        mrr,
        naucs_mrr,
        hit_rate,
        classification,
    ) = calculate_retrieval_scores(new_results, new_qrels, k_values)
    score_dict = make_score_dict(
        ndcg=ndcg,
        _map=_map,
        recall=recall,
        precision=precision,
        naucs=naucs,
        mrr=mrr,
        naucs_mrr=naucs_mrr,
        hit_rate=hit_rate,
        task_scores={},
        classification=classification,
    )
    return {"max_over_subqueries_" + k: v for k, v in score_dict.items()}


def calculate_retrieval_scores(  # noqa: PLR0914
    results: Mapping[str, Mapping[str, float]],
    qrels: RelevantDocumentsType,
    k_values: Sequence[int],
) -> RetrievalEvaluationResult:
    map_string = "map_cut." + ",".join([str(k) for k in k_values])
    ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
    recall_string = "recall." + ",".join([str(k) for k in k_values])
    precision_string = "P." + ",".join([str(k) for k in k_values])
    hit_rate_string = "success." + ",".join([str(k) for k in k_values])

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels,
        {map_string, ndcg_string, recall_string, precision_string, hit_rate_string},
    )
    # Rank first so NaNs are rejected before trec_eval can silently score them.
    mrr_scores = mrr(qrels, results, k_values)
    scores: dict[str, dict[str, float]] = evaluator.evaluate(results)

    (
        ndcg,
        _map,
        recall,
        precision,
        all_ndcgs,
        all_aps,
        all_recalls,
        all_precisions,
        hit_rate,
    ) = parse_metrics_from_scores(scores, k_values)

    # MRR shares the same query confidences but has a separate result field.
    naucs = evaluate_abstention(
        results, {**all_ndcgs, **all_aps, **all_recalls, **all_precisions, **mrr_scores}
    )
    naucs_mrr = {
        key: naucs.pop(key) for key in list(naucs) if key.startswith("nAUC_MRR@")
    }

    avg_mrr = {k: sum(mrr_scores[k]) / len(mrr_scores[k]) for k in mrr_scores}
    return RetrievalEvaluationResult(
        all_scores=scores,
        ndcg=ndcg,
        map=_map,
        recall=recall,
        precision=precision,
        naucs=naucs,
        mrr=avg_mrr,
        naucs_mrr=naucs_mrr,
        hit_rate=hit_rate,
        classification=classification_scores(qrels, results),
    )


def evaluate_abstention(
    results: Mapping[str, Mapping[str, float]],
    metric_scores: dict[str, list[float]],
) -> dict[str, float]:
    """Computes normalized Area Under the Curve on a set of evaluated instances as presented in the paper https://arxiv.org/abs/2402.12997

    Args:
        results: A mapping from query IDs to a dictionary of document IDs and their scores.
        metric_scores: A dictionary mapping metric names to lists of scores for each query.

    Returns:
        A dictionary mapping metric names to their corresponding nAUC scores.
    """
    all_conf_scores = [
        confidence_scores(list(hits.values())) for hits in results.values()
    ]
    conf_fcts = list(all_conf_scores[0].keys())
    all_conf_scores_ = {
        fct: np.array([x[fct] for x in all_conf_scores]) for fct in conf_fcts
    }
    metric_scores_ = {k: np.array(v) for k, v in metric_scores.items()}
    naucs = {}

    for metric_name, scores in metric_scores_.items():
        for fct, conf_scores in all_conf_scores_.items():
            naucs[f"nAUC_{metric_name}_{fct}"] = nauc(conf_scores, scores)

    return naucs


def classification_scores(
    qrels: RelevantDocumentsType,
    results: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Classification metrics treating the top-ranked document of each query as its predicted class.

    The class of a query is its relevant document. If the top-ranked document is relevant, the query counts as
    predicted correctly (so queries with several relevant documents are supported), otherwise the first relevant
    document is the true class. Queries without results are always wrong. For binary AP, a missing positive
    class ranks below retrieved scores, including zero and negative similarities.

    Args:
        qrels: Relevant documents of each query.
        results: Scores of the retrieved documents of each query.

    Returns:
        `f1`, `precision`, `recall` (macro and weighted) and, if there are exactly two classes, `ap`. Empty if no
        query has a relevant document.
    """
    true_labels: list[str] = []
    predictions: list[str] = []
    for query_id, relevant in qrels.items():
        relevant_ids = [doc_id for doc_id, score in relevant.items() if score > 0]
        if not relevant_ids:
            continue
        retrieved = results.get(query_id, {})
        ranked = rank_documents(retrieved.items(), 1)
        top = ranked[0][0] if ranked else None
        true_labels.append(
            top if top is not None and top in relevant_ids else relevant_ids[0]
        )
        predictions.append(top if top is not None else "")

    if not true_labels:
        # no query has a relevant document, so there are no classes to score
        return {}

    scores: dict[str, float] = {
        "f1": sk_metrics.f1_score(
            true_labels, predictions, average="macro", zero_division=0
        ),
        "f1_weighted": sk_metrics.f1_score(
            true_labels, predictions, average="weighted", zero_division=0
        ),
        "precision": sk_metrics.precision_score(
            true_labels, predictions, average="macro", zero_division=0
        ),
        "precision_weighted": sk_metrics.precision_score(
            true_labels, predictions, average="weighted", zero_division=0
        ),
        "recall": sk_metrics.recall_score(
            true_labels, predictions, average="macro", zero_division=0
        ),
        "recall_weighted": sk_metrics.recall_score(
            true_labels, predictions, average="weighted", zero_division=0
        ),
    }

    classes = sorted(set(true_labels))
    if len(classes) == 2:
        positive_class = classes[1]
        missing_score = float(np.finfo(np.float64).min)
        positive_scores = [
            results.get(query_id, {}).get(positive_class, missing_score)
            for query_id, relevant in qrels.items()
            if any(score > 0 for score in relevant.values())
        ]
        binary_labels = [label == positive_class for label in true_labels]
        scores["ap"] = sk_metrics.average_precision_score(
            binary_labels, positive_scores, average="macro"
        )
        scores["ap_weighted"] = sk_metrics.average_precision_score(
            binary_labels, positive_scores, average="weighted"
        )
    return scores
