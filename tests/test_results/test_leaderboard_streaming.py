"""Cache warmup must retain full tuple membership, duplicate rows and metadata."""

from types import SimpleNamespace

import polars as pl
import pytest
from packaging.version import Version
from polars.testing import assert_frame_equal

import mteb
from mteb.results import BenchmarkResults


@pytest.mark.core
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("columns", [[], ["split"], ["subset"], ["split", "subset"]])
@pytest.mark.parametrize("duplicate_task", [False, True])
def test_split_preserves_full_rows(
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    columns: list[str],
    duplicate_task: bool,
) -> None:
    if streaming and Version(pl.__version__) < Version("1.40.0"):
        pytest.skip("The API streaming engine requires Polars >= 1.40")
    task = SimpleNamespace(
        metadata=SimpleNamespace(name="A"), eval_splits=["test"], hf_subsets=["en"]
    )
    bench = SimpleNamespace(name="bench", tasks=[task] * (2 if duplicate_task else 1))
    monkeypatch.setattr(mteb, "get_benchmarks", lambda: [bench])
    rows = [
        {
            "task_name": task_name,
            "split": split,
            "subset": subset,
            "score": score,
            "model_name": "model",
            "experiments": {"embed_dim": 64},
            "language": ["eng"],
        }
        for task_name, split, subset, score in [
            ("A", "test", "en", 0.2),
            ("A", "test", "en", 0.2),
            ("A", "train", "en", 0.9),
            ("A", "test", "fr", 0.8),
            ("B", "test", "en", 0.5),
            (None, "test", "en", 0.1),
        ]
    ]
    keep = ["task_name", "score", "model_name", "experiments", "language", *columns]
    frame = pl.DataFrame(rows).select(keep)
    expected = [
        row
        for row in rows
        if row["task_name"] == "A"
        and ("split" not in columns or row["split"] == "test")
        and ("subset" not in columns or row["subset"] == "en")
    ] * (2 if duplicate_task else 1)
    result = BenchmarkResults.split_leaderboard_frame(frame, streaming=streaming)
    assert_frame_equal(
        result["bench"].sort("score"),
        pl.DataFrame(expected).select(keep).sort("score"),
        check_row_order=False,
    )


@pytest.mark.core
@pytest.mark.parametrize("streaming", [False, True])
def test_split_empty_frame(streaming: bool) -> None:
    assert (
        BenchmarkResults.split_leaderboard_frame(pl.DataFrame(), streaming=streaming)
        == {}
    )
