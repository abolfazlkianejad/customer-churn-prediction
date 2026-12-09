"""Byte-counting request-size regression tests using raw ASGI calls."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from smartpredict.api.app import create_app
from smartpredict.api.dependencies import get_artifacts
from smartpredict.api.routes import endpoints
from smartpredict.config.settings import Environment, Settings
from smartpredict.models.inference import InferenceResult


def _raw_headers(headers: dict[str, str]) -> list[tuple[bytes, bytes]]:
    """Convert a header mapping into ASGI byte headers."""
    return [
        (name.lower().encode("latin-1"), value.encode("latin-1"))
        for name, value in headers.items()
    ]


def _call(
    app: Any,
    *,
    method: str = "POST",
    path: str = "/api/v1/predict",
    chunks: list[bytes] | None = None,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Call an ASGI app directly with controlled body chunks and headers."""
    remaining: Iterator[bytes] = iter(chunks if chunks is not None else [body])

    async def receive() -> dict[str, Any]:
        """Return one request chunk at a time."""
        try:
            chunk = next(remaining)
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.request", "body": chunk, "more_body": True}

    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        """Collect outbound ASGI messages."""
        messages.append(message)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "root_path": "",
        "query_string": b"",
        "headers": _raw_headers(headers or {}),
        "client": ("testclient", 12345),
        "server": ("testserver", 80),
        "path_params": {},
    }
    asyncio.run(app(scope, receive, send))
    start = next(
        message for message in messages if message["type"] == "http.response.start"
    )
    payload = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )
    return start["status"], json.loads(payload or b"{}")


def _app(max_bytes: int = 1024) -> Any:
    """Build an unauthenticated app with a small body ceiling."""
    return create_app(
        settings=Settings(
            _env_file=None,
            allow_unauthenticated=True,
            max_request_bytes=max_bytes,
        )
    )


def test_normal_request_is_allowed() -> None:
    """A small request with an accurate length is not rejected."""
    status, payload = _call(
        _app(), method="GET", path="/api/v1/status", chunks=[]
    )

    assert status == 200
    assert payload["service"] == "smartpredict"


def test_oversized_declared_length_is_rejected_early() -> None:
    """An oversized Content-Length is denied before the body is read."""
    status, payload = _call(
        _app(),
        body=b"small",
        headers={"content-length": "2048"},
    )

    assert status == 413
    assert payload["detail"]["code"] == "request_too_large"


def test_missing_content_length_still_counts_streamed_bytes() -> None:
    """Missing headers cannot bypass the real byte counter."""
    status, payload = _call(
        _app(), chunks=[b"a" * 600, b"b" * 600]
    )

    assert status == 413
    assert payload["detail"]["code"] == "request_too_large"


def test_chunked_request_is_size_limited() -> None:
    """Chunked transfer encoding is counted across every chunk."""
    status, payload = _call(
        _app(),
        chunks=[b"c" * 600, b"d" * 600],
        headers={"transfer-encoding": "chunked"},
    )

    assert status == 413
    assert payload["detail"]["code"] == "request_too_large"


def test_false_content_length_cannot_hide_extra_bytes() -> None:
    """A small declared length does not override observed body bytes."""
    status, payload = _call(
        _app(),
        body=b"z" * 1500,
        headers={"content-length": "1"},
    )

    assert status == 413
    assert payload["detail"]["code"] == "request_too_large"


def test_batch_payload_over_limit_returns_the_same_413() -> None:
    """Oversized batch requests use the identical structured response."""
    body = json.dumps({"records": [{"note": "x" * 2000}]}).encode("utf-8")
    status, payload = _call(
        _app(),
        path="/api/v1/predict/batch",
        body=body,
        headers={"content-length": str(len(body))},
    )

    assert status == 413
    assert payload["detail"] == {
        "code": "request_too_large",
        "message": "Request body exceeds the configured limit.",
    }


def test_invalid_content_length_is_a_client_error() -> None:
    """A malformed declared length is rejected without reading the body."""
    status, payload = _call(
        _app(),
        body=b"{}",
        headers={"content-length": "not-a-number"},
    )

    assert status == 400
    assert payload["detail"]["code"] == "invalid_request"


_REQUEST_TOO_LARGE = {
    "code": "request_too_large",
    "message": "Request body exceeds the configured limit.",
}
_LIMIT = 1024


def _padded_json(total: int) -> bytes:
    """Build a valid JSON object with exactly ``total`` UTF-8 bytes."""
    payload = {"note": ""}
    empty = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload["note"] = "x" * (total - len(empty))
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    assert len(body) == total
    return body


def _stub_client(
    monkeypatch: pytest.MonkeyPatch, *, max_bytes: int = _LIMIT
) -> tuple[TestClient, list[int]]:
    """Build the real app with injected artifacts and a recording prediction stub."""
    calls: list[int] = []

    def fake_predict(records: Any, *_: Any, **__: Any) -> InferenceResult:
        """Return deterministic predictions without loading a model."""
        count = len(records)
        calls.append(count)
        return InferenceResult(
            labels=np.zeros(count, dtype=int),
            probabilities=np.zeros(count, dtype=float),
            feature_names=("stub_feature",),
            n_records=count,
            threshold=0.5,
        )

    monkeypatch.setattr(endpoints, "predict_from_raw", fake_predict)
    artifacts = SimpleNamespace(
        spec=SimpleNamespace(id_column="customerID"),
        preprocessor=None,
        model=None,
        metadata={},
        feature_names=("stub_feature",),
        selected_model="stub",
        threshold=0.5,
    )
    app = create_app(
        settings=Settings(
            _env_file=None,
            environment=Environment.DEVELOPMENT,
            allow_unauthenticated=True,
            max_request_bytes=max_bytes,
        )
    )
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    return TestClient(app, raise_server_exceptions=False), calls


def _assert_too_large(response: Any) -> None:
    """Assert the one canonical 413 contract."""
    assert response.status_code == 413
    assert response.json() == {"detail": _REQUEST_TOO_LARGE}


def test_fastapi_accepts_normal_json_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small POST reaches the endpoint and returns a normal prediction."""
    client, calls = _stub_client(monkeypatch)

    response = client.post("/api/v1/predict", json={"note": "normal"})

    assert response.status_code == 200
    assert response.json()["n_records"] == 1
    assert calls == [1]


def test_fastapi_rejects_oversized_request_with_content_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A declared body above the limit is rejected before endpoint execution."""
    client, calls = _stub_client(monkeypatch)
    body = _padded_json(_LIMIT + 1)

    response = client.post(
        "/api/v1/predict",
        content=body,
        headers={
            "content-type": "application/json",
            "content-length": str(len(body)),
        },
    )

    _assert_too_large(response)
    assert calls == []


def test_fastapi_rejects_oversized_request_without_content_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A streamed body without Content-Length is still counted and rejected."""
    client, calls = _stub_client(monkeypatch)
    status, payload = _call(
        client.app,
        chunks=[b"a" * 600, b"b" * 600],
    )

    assert status == 413
    assert payload == {"detail": _REQUEST_TOO_LARGE}
    assert calls == []


def test_fastapi_rejects_chunked_oversized_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked transfer encoding cannot bypass the received-byte count."""
    client, calls = _stub_client(monkeypatch)
    status, payload = _call(
        client.app,
        chunks=[b"c" * 600, b"d" * 600],
        headers={"transfer-encoding": "chunked"},
    )

    assert status == 413
    assert payload == {"detail": _REQUEST_TOO_LARGE}
    assert calls == []


def test_fastapi_rejects_false_content_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small declared length cannot hide a larger actual body."""
    client, calls = _stub_client(monkeypatch)
    status, payload = _call(
        client.app,
        body=b"z" * 1500,
        headers={"content-length": "1"},
    )

    assert status == 413
    assert payload == {"detail": _REQUEST_TOO_LARGE}
    assert calls == []


def test_fastapi_accepts_request_exactly_at_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid request exactly at the limit is not rejected."""
    client, calls = _stub_client(monkeypatch)
    body = _padded_json(_LIMIT)

    response = client.post(
        "/api/v1/predict",
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 200
    assert response.json()["n_records"] == 1
    assert calls == [1]


def test_fastapi_rejects_request_one_byte_over_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid request one byte above the limit is rejected."""
    client, calls = _stub_client(monkeypatch)
    body = _padded_json(_LIMIT + 1)

    response = client.post(
        "/api/v1/predict",
        content=body,
        headers={"content-type": "application/json"},
    )

    _assert_too_large(response)
    assert calls == []


def test_fastapi_accepts_valid_batch_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small batch reaches the endpoint and returns all predictions."""
    client, calls = _stub_client(monkeypatch)

    response = client.post(
        "/api/v1/predict/batch",
        json={"records": [{"note": "a"}, {"note": "b"}]},
    )

    assert response.status_code == 200
    assert response.json()["n_records"] == 2
    assert calls == [2]


def test_fastapi_rejects_oversized_batch_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized batch returns the same canonical 413 before execution."""
    client, calls = _stub_client(monkeypatch)
    body = json.dumps(
        {"records": [{"note": "x" * (_LIMIT + 1)}]},
        separators=(",", ":"),
    ).encode("utf-8")

    response = client.post(
        "/api/v1/predict/batch",
        content=body,
        headers={"content-type": "application/json"},
    )

    _assert_too_large(response)
    assert calls == []


def test_fastapi_returns_consistent_413_for_declared_and_streamed_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declared and streamed oversized requests share one response contract."""
    client, calls = _stub_client(monkeypatch)
    declared = client.post(
        "/api/v1/predict",
        content=_padded_json(_LIMIT + 1),
        headers={"content-type": "application/json"},
    )
    streamed_status, streamed_payload = _call(
        client.app,
        chunks=[b"a" * 700, b"b" * 700],
    )

    _assert_too_large(declared)
    assert streamed_status == 413
    assert streamed_payload == declared.json()
    assert calls == []
