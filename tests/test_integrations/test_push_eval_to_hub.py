from __future__ import annotations

from pathlib import Path

import huggingface_hub
import pytest
import yaml

import mteb
from mteb.abstasks import abstask
from mteb.benchmarks import benchmark as benchmark_module


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Record `upload_file` calls, reading the content as the real upload does."""
    calls = []

    def upload_file(*, path_or_fileobj: str | bytes, **kwargs: object) -> None:
        if isinstance(path_or_fileobj, str):
            path_or_fileobj = Path(path_or_fileobj).read_bytes()
        calls.append({"content": path_or_fileobj, **kwargs})

    monkeypatch.setattr(huggingface_hub, "upload_file", upload_file)
    monkeypatch.setattr(abstask, "_get_file_on_hub", lambda **kwargs: None)
    monkeypatch.setattr(benchmark_module, "_get_file_on_hub", lambda **kwargs: None)
    return calls


def test_task_push_eval_to_hub(uploads: list[dict]) -> None:
    task = mteb.get_task("NanoNQRetrieval")

    task.push_eval_to_hub()

    [upload] = uploads
    assert upload["repo_id"] == task.metadata.dataset["path"]
    assert upload["path_in_repo"] == "eval.yaml"
    content = yaml.safe_load(upload["content"].decode("utf-8"))
    assert content["tasks"][0]["id"] == "NanoNQRetrieval"


def test_benchmark_push_eval_to_hub(uploads: list[dict]) -> None:
    benchmark = mteb.Benchmark(
        name="Demo",
        tasks=mteb.get_tasks(tasks=["NanoNQRetrieval"]),
        benchmark_hf_repo="org/demo",
    )

    benchmark.push_eval_to_hub()

    [upload] = uploads
    assert upload["repo_id"] == "org/demo"
    assert yaml.safe_load(upload["content"].decode("utf-8"))["name"] == "Demo"
