"""Explicit authentication coverage for GET /api/v1/status."""

from __future__ import annotations

from fastapi.testclient import TestClient

from smartpredict.api.app import create_app
from smartpredict.config.settings import Settings


def _client() -> TestClient:
    """Build a client requiring a configured API key; no artifacts are needed."""
    app = create_app(
        Settings(_env_file=None, api_key="top-secret", allow_unauthenticated=False)
    )
    return TestClient(app, raise_server_exceptions=False)


def test_status_rejects_missing_api_key() -> None:
    """A missing X-API-Key header is rejected when an API key is configured."""
    assert _client().get("/api/v1/status").status_code == 401


def test_status_rejects_invalid_api_key() -> None:
    """An incorrect X-API-Key header is rejected when an API key is configured."""
    response = _client().get(
        "/api/v1/status", headers={"X-API-Key": "wrong-secret"}
    )
    assert response.status_code == 401


def test_status_accepts_valid_api_key_without_loading_artifacts() -> None:
    """A valid X-API-Key header succeeds; /status never loads model artifacts."""
    response = _client().get(
        "/api/v1/status", headers={"X-API-Key": "top-secret"}
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "smartpredict"
    assert "checked_at" in payload
