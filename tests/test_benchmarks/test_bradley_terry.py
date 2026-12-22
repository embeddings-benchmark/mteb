"""Tests for mteb.benchmarks._bradley_terry (BT score aggregation of per-task scores)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

import mteb
from mteb.benchmarks.benchmark import Benchmark, RtebBenchmark
from tests.conftest import _skip_if_datasets_too_old

TASKS = ["t1", "t2", "t3", "t4"]
MODEL_A = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_B = "mteb/baseline-random-encoder"


def _scores(**rows: dict[str, float]) -> dict[str, dict[str, float]]:
    return rows


def _rate(rows: dict[str, dict[str, float]], tasks: list[str], **kwargs: int):
    """Rate rows named by plain strings; keys are ``(name, "")`` for the API's form."""
    from mteb.benchmarks._bradley_terry import compute_bt_score

    res = compute_bt_score({(name, ""): v for name, v in rows.items()}, tasks, **kwargs)
    return {name: r for (name, _), r in res.items()}


def test_strict_dominance_orders_models():
    res = _rate(
        _scores(
            a=dict.fromkeys(TASKS, 3.0),
            b=dict.fromkeys(TASKS, 2.0),
            c=dict.fromkeys(TASKS, 1.0),
        ),
        TASKS,
        n_boot=0,
    )
    assert res["a"].score > res["b"].score > res["c"].score
    assert all(r.low is None and r.high is None for r in res.values())


def test_identical_models_tie_and_center_on_base():
    from mteb.benchmarks._bradley_terry import BT_SCORE_BASE

    res = _rate(
        _scores(a=dict.fromkeys(TASKS, 0.5), b=dict.fromkeys(TASKS, 0.5)),
        TASKS,
        n_boot=0,
    )
    assert res["a"].score == pytest.approx(res["b"].score)
    assert res["a"].score == pytest.approx(BT_SCORE_BASE)


def test_mean_bt_score_is_base():
    from mteb.benchmarks._bradley_terry import BT_SCORE_BASE

    res = _rate(
        _scores(
            a={"t1": 3, "t2": 1, "t3": 2, "t4": 5},
            b={"t1": 2, "t2": 3, "t3": 1, "t4": 4},
            c={"t1": 1, "t2": 2, "t3": 3, "t4": 1},
        ),
        TASKS,
        n_boot=0,
    )
    assert sum(r.score for r in res.values()) / 3 == pytest.approx(BT_SCORE_BASE)


def test_only_shared_tasks_affect_pairwise_ratings():
    rows = _scores(a={"t1": 1.0, "t2": 0.9}, b={"t1": 2.0})
    shared = _rate(rows, ["t1"], n_boot=0)
    full = _rate(rows, TASKS, n_boot=0)
    assert full == shared
    assert full["b"].score > full["a"].score


def test_invariant_to_monotone_rescale_of_a_task():
    base = {
        "a": {"t1": 0.2, "t2": 70.0, "t3": 0.5, "t4": 3.0},
        "b": {"t1": 0.4, "t2": 60.0, "t3": 0.1, "t4": 2.0},
        "c": {"t1": 0.3, "t2": 65.0, "t3": 0.9, "t4": 1.0},
    }
    scaled = {k: {**v, "t2": math.log(v["t2"]) * 100} for k, v in base.items()}
    r1 = _rate(base, TASKS, n_boot=0)
    r2 = _rate(scaled, TASKS, n_boot=0)
    for k in base:
        assert r1[k].score == pytest.approx(r2[k].score)


def test_ci_contains_point_estimate_and_is_deterministic():
    data = {
        "a": {"t1": 3, "t2": 1, "t3": 2, "t4": 5},
        "b": {"t1": 2, "t2": 3, "t3": 1, "t4": 4},
        "c": {"t1": 1, "t2": 2, "t3": 3, "t4": 1},
    }
    r1 = _rate(data, TASKS, n_boot=30, seed=7)
    r2 = _rate(data, TASKS, n_boot=30, seed=7)
    assert r1 == r2
    for r in r1.values():
        assert r.low is not None and r.high is not None
        assert r.low <= r.score <= r.high


def test_degenerate_inputs_return_empty():
    assert _rate({"a": {"t1": 1.0}}, TASKS) == {}
    assert _rate({"a": {"t1": 1.0}, "b": {"t1": 2.0}}, []) == {}


def test_missing_scores_do_not_count_as_wins_or_draws():
    from mteb.benchmarks._bradley_terry import _task_win_matrices

    nan = float("nan")
    out = _task_win_matrices(np.array([[1.0, nan], [1.0, nan], [nan, nan]]))
    np.testing.assert_array_equal(out[0], [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]])
    assert not out[1].any()


@_skip_if_datasets_too_old
def test_rteb_summary_rates_public_tasks_only():
    public, private = "Banking77Classification", "NanoSCIDOCSRetrieval"
    bench = RtebBenchmark(name="MockRteb", tasks=mteb.get_tasks([public, private]))
    frame = pl.DataFrame(
        {
            "model_name": [MODEL_A, MODEL_B] * 2,
            "task_name": [public] * 2 + [private] * 2,
            "split": ["test"] * 4,
            "subset": ["default"] * 4,
            "score": [0.9, 0.1, 0.1, 0.9],
            "is_public": [True, True, False, False],
        }
    )

    df = bench._create_summary_table(frame).df

    # With the private task counted, the two models would tie at 1000.
    scores = dict(zip(df["Model"], df["BT Score"], strict=True))
    assert scores[MODEL_A] > scores[MODEL_B]


@_skip_if_datasets_too_old
def test_summary_ignores_models_it_does_not_list():
    task = "Banking77Classification"
    bench = Benchmark(name="MockBenchmark", tasks=mteb.get_tasks([task]))
    frame = pl.DataFrame(
        {
            "model_name": [MODEL_A, MODEL_B, "org/not-registered"],
            "task_name": [task] * 3,
            "split": ["test"] * 3,
            "subset": ["default"] * 3,
            "score": [0.9, 0.1, 0.5],
        }
    )

    listed = bench._create_summary_table(frame.head(2)).df
    with_unlisted = bench._create_summary_table(frame).df

    assert with_unlisted["BT Score"].to_list() == listed["BT Score"].to_list()
