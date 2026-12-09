"""Mocked HTTPX tests for the typed SmartPredict API client."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from dashboard.api_client import (
    ApiClientConfig,
    SmartPredictApiClient,
    SmartPredictApiError,
    redact_secrets,
    serialize_batch_request,
)
from dashboard.config import MissingConfigurationError, load_api_config, load_api_prefix

_HEALTH = {
    "status": "ok",
    "artifacts_ready": True,
    "model_loaded": True,
    "preprocessor_loaded": True,
    "model_name": "xgboost",
}
_PREDICTION = {
    "labels": [1],
    "probabilities": [0.9],
    "feature_names": ["f"],
    "customer_ids": ["C-1"],
    "n_records": 1,
    "threshold": 0.46,
}


def _client(handler: Any, *, api_key: str = "server-secret") -> SmartPredictApiClient:
    """Build client with MockTransport; no live API or real credentials."""
    return SmartPredictApiClient(
        ApiClientConfig(
            base_url="http://api.test",
            api_key=api_key,
            api_key_header="X-API-Key",
            connect_timeout=1.0,
            read_timeout=2.0,
        ),
        api_prefix="/api/v1",
        transport=httpx.MockTransport(handler),
    )


def test_api_client_authentication_header() -> None:
    """API key is sent as X-API-Key and never placed in URL/content."""
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = request.headers
        seen["url"] = str(request.url)
        seen["content"] = request.content
        return httpx.Response(200, json=_HEALTH)

    client = _client(handler)
    assert client.get_health()["status"] == "ok"
    assert seen["headers"]["X-API-Key"] == "server-secret"
    assert "server-secret" not in seen["url"]
    assert b"server-secret" not in seen["content"]
    assert "server-secret" not in repr(client)
    client.close()


def test_successful_get_requests() -> None:
    """All read-only GET methods parse actual response structures."""

    def handler(request: httpx.Request) -> httpx.Response:
        route = request.url.path
        if route.endswith("/health"):
            return httpx.Response(200, json=_HEALTH)
        if route.endswith("/status"):
            return httpx.Response(
                200, json={"service": "smartpredict", "checked_at": "now"}
            )
        if route.endswith("/schema"):
            return httpx.Response(200, json={"schema_version": "1.0", "fields": []})
        if route.endswith("/limits"):
            return httpx.Response(
                200,
                json={
                    "max_batch_records": 1000,
                    "max_request_bytes": 1000000,
                    "batch_enabled": True,
                    "supported_prediction_modes": ["single", "batch"],
                },
            )
        if route.endswith("/model/info"):
            return httpx.Response(
                200,
                json={
                    "selected_model": "xgboost",
                    "feature_count": 45,
                    "feature_names": ["f"],
                    "decision_threshold": 0.46,
                    "metadata": {},
                },
            )
        return httpx.Response(
            404, json={"detail": {"code": "not_found", "message": "Not Found"}}
        )

    with _client(handler) as client:
        assert client.get_health() == _HEALTH
        assert client.get_status()["service"] == "smartpredict"
        assert client.get_schema()["schema_version"] == "1.0"
        assert client.get_limits()["max_batch_records"] == 1000
        assert client.get_model_info()["decision_threshold"] == 0.46


def test_successful_prediction_requests() -> None:
    """Predict and predict_batch send exact JSON; no partial success fallback."""
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"path": request.url.path, "body": json.loads(request.content)})
        return httpx.Response(200, json=_PREDICTION)

    with _client(handler) as client:
        record = {"customerID": "C-1", "tenure": 3}
        assert client.predict(record)["labels"] == [1]
        assert client.predict_batch([record])["n_records"] == 1

    assert seen[0] == {"path": "/api/v1/predict", "body": record}
    assert seen[1] == {"path": "/api/v1/predict/batch", "body": {"records": [record]}}


def test_serialize_batch_request_strict_json() -> None:
    """Batch body is compact JSON records; NaN/Infinity are not emitted."""
    body = serialize_batch_request(
        [{"customerID": "C-1", "TotalCharges": float("nan")}]
    )
    decoded = json.loads(body.decode("utf-8"))
    assert decoded == {"records": [{"customerID": "C-1", "TotalCharges": ""}]}
    assert b"NaN" not in body


@pytest.mark.parametrize(
    "exception",
    [httpx.ReadTimeout("timeout"), httpx.ConnectTimeout("timeout")],
)
def test_timeout_handling(exception: httpx.HTTPError) -> None:
    """Timeouts become SmartPredictApiError, never fake predictions."""

    def handler(_: httpx.Request) -> httpx.Response:
        raise exception

    with _client(handler) as client, pytest.raises(SmartPredictApiError) as exc_info:
        client.predict({"customerID": "C-1"})
    assert exc_info.value.code == "timeout"
    assert exc_info.value.status_code is None
    assert "server-secret" not in str(exc_info.value)


def test_connection_failure_handling() -> None:
    """Connection errors are explicit."""

    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    with _client(handler) as client, pytest.raises(SmartPredictApiError) as exc_info:
        client.get_health()
    assert exc_info.value.code == "connection_error"
    assert "offline" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "unauthorized"),
        (403, "forbidden"),
        (413, "request_too_large"),
        (422, "validation_error"),
        (500, "internal_error"),
    ],
)
def test_http_error_handling_and_structured_envelope(status: int, code: str) -> None:
    """Parse actual FastAPI envelope for 401/403/413/422/unexpected errors."""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "detail": {
                    "code": code,
                    "message": f"backend says {status}",
                    "errors": [{"loc": ["body"], "msg": "bad", "type": "x"}],
                }
            },
        )

    with _client(handler) as client, pytest.raises(SmartPredictApiError) as exc_info:
        client.predict({"customerID": "C-1"})
    error = exc_info.value
    assert error.status_code == status
    assert error.code == code
    if status not in {401, 403}:
        assert error.message == f"backend says {status}"
        assert error.errors[0]["loc"] == ["body"]
    assert "server-secret" not in str(error)


def test_unexpected_non_json_error_is_safe() -> None:
    """Raw HTML/text from a proxy is not rendered or returned."""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>bad gateway</html>")

    with _client(handler) as client, pytest.raises(SmartPredictApiError) as exc_info:
        client.get_model_info()
    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "The SmartPredict API request failed."
    assert "bad gateway" not in str(exc_info.value)


def test_secret_redaction() -> None:
    """Secrets are redacted if they appear in error text."""
    assert redact_secrets("key=server-secret", ["server-secret"]) == "key=[REDACTED]"
    assert "server-secret" not in repr(
        ApiClientConfig(base_url="x", api_key="server-secret")
    )


def test_missing_configuration() -> None:
    """Missing API key/base config fails closed without revealing values."""
    with pytest.raises(MissingConfigurationError, match="SMARTPREDICT_API_KEY"):
        load_api_config(
            secrets={},
            environ={"SMARTPREDICT_API_BASE_URL": "http://api.test"},
        )
    with pytest.raises(MissingConfigurationError, match="SMARTPREDICT_CONNECT_TIMEOUT"):
        load_api_config(
            secrets={},
            environ={
                "SMARTPREDICT_API_KEY": "x",
                "SMARTPREDICT_CONNECT_TIMEOUT": "nope",
            },
        )


def test_server_side_configuration_and_prefix() -> None:
    """Server-side secrets/env are supported; defaults are secure; no UI inputs."""
    config = load_api_config(
        secrets={
            "SMARTPREDICT_API_KEY": "server-secret",
            "SMARTPREDICT_API_KEY_HEADER": "X-API-Key",
        },
        environ={"SMARTPREDICT_API_BASE_URL": "http://api.test"},
    )
    assert config.api_key == "server-secret"
    assert config.api_key_header == "X-API-Key"
    assert config.connect_timeout == 5.0
    assert config.read_timeout == 30.0
    assert "server-secret" not in repr(config)
    assert load_api_prefix(secrets={}, environ={}) == "/api/v1"
    assert (
        load_api_prefix(secrets={}, environ={"SMARTPREDICT_API_PREFIX": "v2"}) == "/v2"
    )
