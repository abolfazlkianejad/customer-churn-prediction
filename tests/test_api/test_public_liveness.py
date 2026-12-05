"""Public minimal liveness must not weaken protected API authentication."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from smartpredict.api.app import create_app
from smartpredict.api.dependencies import ModelArtifacts, get_artifacts
from smartpredict.config.settings import Environment, Settings


def _settings() -> Settings:
    """Build production-like settings with a synthetic test key."""
    return Settings(
        _env_file=None,
        environment=Environment.PRODUCTION,
        api_key="test-key",
        allow_unauthenticated=False,
    )


def _forbidden_artifacts() -> ModelArtifacts:
    """Prove liveness never requests model artifacts."""
    msg = "liveness must not access artifacts"
    raise AssertionError(msg)


def test_health_live_is_public_minimal_and_does_not_load_artifacts() -> None:
    """Render liveness needs no key, exposes no details, and reads no model."""
    app = create_app(settings=_settings())
    app.dependency_overrides[get_artifacts] = _forbidden_artifacts
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.text == '{"status":"ok"}'

    with_key = client.get("/health/live", headers={"X-API-Key": "wrong-key"})
    assert with_key.status_code == 200
    assert with_key.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("method", "path", "json"),
    [
        ("GET", "/api/v1/health", None),
        ("GET", "/api/v1/model/info", None),
        ("POST", "/api/v1/predict", {}),
        ("POST", "/api/v1/predict/batch", {"records": []}),
    ],
)
def test_public_liveness_does_not_weaken_protected_routes(
    method: str, path: str, json: dict[str, object] | None
) -> None:
    """Missing and invalid keys remain rejected on readiness/model/inference."""
    app = create_app(settings=_settings())
    app.dependency_overrides[get_artifacts] = _forbidden_artifacts
    client = TestClient(app, raise_server_exceptions=False)

    missing = client.request(method, path, json=json)
    invalid = client.request(method, path, json=json, headers={"X-API-Key": "wrong"})

    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert missing.json()["detail"]["code"] == "unauthorized"
    assert invalid.json()["detail"]["code"] == "unauthorized"
