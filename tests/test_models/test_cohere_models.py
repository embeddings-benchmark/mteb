from unittest import mock

import pytest

pytest.importorskip("cohere")

from mteb.models.model_implementations.cohere_models import (
    CohereTextEmbeddingModel,
    retry_with_rate_limit,
)


class _Dummy:
    def __init__(self, **attrs: int) -> None:
        self.calls = 0
        for k, v in attrs.items():
            setattr(self, k, v)

    @retry_with_rate_limit(max_retries=5, max_rpm=6000)
    def run(self):
        self.calls += 1
        raise RuntimeError("503 transient")


@pytest.mark.parametrize(("max_retries", "expected_calls"), [(2, 3), (0, 1)])
def test_max_retries_counts_retries(max_retries, expected_calls):
    obj = _Dummy(max_retries=max_retries)
    with mock.patch("time.sleep"), pytest.raises(RuntimeError):
        obj.run()
    assert obj.calls == expected_calls


def test_decorator_default_is_retries_not_attempts():
    obj = _Dummy()
    with mock.patch("time.sleep"), pytest.raises(RuntimeError):
        obj.run()
    assert obj.calls == 6


def test_model_honors_max_retries(monkeypatch):
    monkeypatch.setenv("CO_API_KEY", "dummy")
    model = CohereTextEmbeddingModel(
        "Cohere/Cohere-embed-english-v3.0", revision="1", max_retries=1, max_rpm=6000
    )
    assert model.max_retries == 1
    assert model.max_rpm == 6000
    client = mock.Mock()
    client.embed.side_effect = RuntimeError("503 transient")
    model._client = client
    with mock.patch("time.sleep"), pytest.raises(RuntimeError):
        model._embed_func(texts=["x"])
    assert client.embed.call_count == 2
