from __future__ import annotations

import gzip

import pytest
from starlette.requests import Request

from mteb.api.routes import _cached_json
from mteb.api.serialization import serialize_bytes


def _request(accept_encoding: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(b"accept-encoding", accept_encoding.encode())],
        }
    )


@pytest.mark.parametrize(
    ("accept_encoding", "expected_encoding"),
    [
        ("gzip", "gzip"),
        ("GZip", "gzip"),
        ("gzip;q=0.5", "gzip"),
        ("br, gzip ; q = 0.5", "gzip"),
        ("gzip;q=0", None),
        ("br, gzip;q=0", None),
        ("gzip;q=0.000", None),
        ("gzip;q=invalid", None),
        ("gzip;q=0.0000", None),
        ("gzip;q=1.001", None),
        ("br", None),
    ],
)
def test_cached_json_respects_gzip_quality(
    accept_encoding: str, expected_encoding: str | None
) -> None:
    body = b'{"text":"' + b"a" * 2048 + b'"}'
    payload = serialize_bytes(body)

    response = _cached_json(_request(accept_encoding), payload)

    assert response.headers.get("content-encoding") == expected_encoding
    if expected_encoding == "gzip":
        assert gzip.decompress(response.body) == body
    else:
        assert response.body == body
