from __future__ import annotations

from typing import Any

import pytest
import requests

from mteb.models.model_implementations import mcinext_models
from mteb.models.model_implementations.mcinext_models import (
    APIError,
    HakimModelWrapper,
)


@pytest.fixture
def wrapper(monkeypatch: pytest.MonkeyPatch) -> HakimModelWrapper:
    monkeypatch.setenv("MCINEXT_API_KEY", "test-key")
    monkeypatch.setattr(mcinext_models.time, "sleep", lambda _: None)
    return HakimModelWrapper(
        model_name="MCINext/Hakim", revision="1", api_model_name="hakim"
    )


def test_client_error_is_not_retried(
    wrapper: HakimModelWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_post(*args: Any, **kwargs: Any) -> requests.Response:
        calls.append(1)
        response = requests.Response()
        response.status_code = 401
        return response

    monkeypatch.setattr(mcinext_models.requests, "post", fake_post)

    with pytest.raises(APIError) as exc_info:
        wrapper._make_api_request({"input": ["a"]})

    assert exc_info.value.status_code == 401
    assert len(calls) == 1
