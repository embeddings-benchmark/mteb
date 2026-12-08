from __future__ import annotations

import io
import json

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from mteb.models.model_implementations import bedrock_models


def _body(payload: dict) -> dict:
    raw = json.dumps(payload).encode()
    return {
        "body": StreamingBody(io.BytesIO(raw), len(raw)),
        "contentType": "application/json",
    }


@pytest.fixture
def stubbed_model(monkeypatch):
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="dummy",
        aws_secret_access_key="dummy",  # noqa: S106
    )
    monkeypatch.setattr(
        bedrock_models, "get_bedrock_runtime_client", lambda *a, **k: client
    )
    model = bedrock_models.BedrockModel(
        model_name="test",
        model_id="amazon.titan-embed-text-v1",
        provider="amazon",
        max_tokens=8192,
    )
    with Stubber(client) as stubber:
        yield model, stubber


def test_titan_token_limit_error_retries_with_shorter_input(stubbed_model):
    model, stubber = stubbed_model
    stubber.add_client_error(
        "invoke_model",
        service_error_code="ValidationException",
        service_message=(
            "400 Bad Request: Too many input tokens. Max input tokens: 8192, "
            "request input token count: 9000"
        ),
        http_status_code=400,
    )
    stubber.add_response("invoke_model", _body({"embedding": [0.1, 0.2]}))

    result = model._encode_amazon(["x" * 30000])

    assert result.shape == (1, 2)
    assert result[0].tolist() == pytest.approx([0.1, 0.2])
    stubber.assert_no_pending_responses()


def test_other_client_errors_are_raised(stubbed_model):
    model, stubber = stubbed_model
    stubber.add_client_error(
        "invoke_model",
        service_error_code="AccessDeniedException",
        service_message="request input token count: 9000",
        http_status_code=403,
    )

    with pytest.raises(ClientError):
        model._encode_amazon(["hello"])
