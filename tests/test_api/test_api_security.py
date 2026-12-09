"""Regression tests for sanitized errors and API request guards."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from smartpredict.api.app import create_app
from smartpredict.api.dependencies import ModelArtifacts, get_artifacts
from smartpredict.api.routes import endpoints
from smartpredict.config.schema import CandidateModelConfig
from smartpredict.config.settings import Environment, Settings
from smartpredict.core.exceptions import PredictionError, PredictionValidationError
from smartpredict.models.training import TrainingService


def _artifacts(prepared_training_data: dict[str, Any]) -> ModelArtifacts:
    """Build in-memory artifacts from synthetic records."""
    spec = prepared_training_data["spec"]
    split = prepared_training_data["split"]
    trained = TrainingService().train(
        "logistic_regression",
        CandidateModelConfig(params={"max_iter": 100}),
        prepared_training_data["features"],
        split.train[spec.target_column],
        split.validation[spec.target_column],
        seed=42,
        positive_label=spec.positive_label,
    )
    return ModelArtifacts(
        spec=spec,
        preprocessor=prepared_training_data["preprocessor"],
        model=trained.model,
        metadata={"model": {"selected": "xgboost", "parameters": {}}},
        feature_names=tuple(
            str(name)
            for name in prepared_training_data[
                "preprocessor"
            ].get_feature_names_out()
        ),
        selected_model="xgboost",
    )


def _client(
    artifacts: ModelArtifacts, settings: Settings | None = None
) -> TestClient:
    """Build a client with artifacts injected and no lifespan side effects.

    When no settings are supplied, the client explicitly opts into the
    unauthenticated test mode so contract tests isolate behavior other than
    authentication. Authentication-specific tests pass their own settings.
    """
    effective = settings or Settings(_env_file=None, allow_unauthenticated=True)
    app = create_app(settings=effective)
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    return TestClient(app, raise_server_exceptions=False)


def _prediction_response(
    prepared_training_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> Any:
    """Issue one prediction after injecting an inference failure."""

    def failing_prediction(*_: Any, **__: Any) -> None:
        """Raise the supplied error from the inference boundary."""
        raise error

    monkeypatch.setattr(endpoints, "predict_from_raw", failing_prediction)
    record = json.loads(
        prepared_training_data["split"].validation.head(1).to_json(orient="records")
    )[0]
    return _client(_artifacts(prepared_training_data)).post(
        "/api/v1/predict", json=record
    )


def test_prediction_runtime_errors_are_internal_and_path_redacted(
    prepared_training_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Internal prediction failures become generic 500 responses."""
    secret_path = r"C:\secrets\private_model.pkl"
    response = _prediction_response(
        prepared_training_data,
        monkeypatch,
        PredictionError(f"Inference failed at {secret_path}"),
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["code"] == "internal_error"
    assert detail["message"] == "Internal application error."
    assert "secrets" not in json.dumps(response.json())
    assert "private_model.pkl" not in json.dumps(response.json())


def test_prediction_validation_errors_are_client_errors_and_path_redacted(
    prepared_training_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Input validation failures stay distinct from runtime failures."""
    secret_path = r"C:\secrets\private_model.pkl"
    response = _prediction_response(
        prepared_training_data,
        monkeypatch,
        PredictionValidationError(f"Inference failed at {secret_path}"),
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "validation_failed"
    assert "[redacted]" in detail["message"]
    assert "secrets" not in detail["message"]
    assert "private_model.pkl" not in detail["message"]


def test_api_key_is_required_when_configured(
    prepared_training_data: dict[str, Any]
) -> None:
    """A configured shared secret rejects unauthenticated requests."""
    client = _client(
        _artifacts(prepared_training_data),
        Settings(_env_file=None, api_key="top-secret"),
    )

    assert client.get("/api/v1/health").status_code == 401
    response = client.get(
        "/api/v1/health", headers={"X-API-Key": "top-secret"}
    )
    assert response.status_code == 200


def test_oversized_request_is_rejected(prepared_training_data: dict[str, Any]) -> None:
    """The declared body-size ceiling rejects large payloads early."""
    client = _client(
        _artifacts(prepared_training_data),
        Settings(_env_file=None, max_request_bytes=1024, allow_unauthenticated=True),
    )

    response = client.post(
        "/api/v1/predict", json={"note": "x" * 5000}
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "request_too_large"


def test_batch_size_limit_is_enforced(prepared_training_data: dict[str, Any]) -> None:
    """Batch prediction is bounded by an explicit configuration value."""
    records = json.loads(
        prepared_training_data["split"]
        .validation.head(3)
        .to_json(orient="records")
    )
    client = _client(
        _artifacts(prepared_training_data),
        Settings(_env_file=None, max_batch_records=2, allow_unauthenticated=True),
    )

    response = client.post("/api/v1/predict/batch", json={"records": records})

    assert response.status_code == 400
    assert "configured maximum is 2" in response.json()["detail"]["message"]


def test_production_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production configuration fails loudly without credentials."""
    monkeypatch.delenv("SMARTPREDICT_API_KEY", raising=False)
    monkeypatch.delenv("SMARTPREDICT_ALLOW_UNAUTHENTICATED", raising=False)

    with pytest.raises(ValidationError, match="SMARTPREDICT_API_KEY is required"):
        Settings(_env_file=None, environment=Environment.PRODUCTION)


def test_non_ascii_api_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys that hmac.compare_digest cannot safely compare fail at startup."""
    monkeypatch.delenv("SMARTPREDICT_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="ASCII"):
        Settings(_env_file=None, api_key="clé-secret")


def test_production_auth_accepts_only_the_configured_key(
    prepared_training_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid, invalid, and missing credentials are handled consistently."""
    monkeypatch.delenv("SMARTPREDICT_API_KEY", raising=False)
    settings = Settings(
        _env_file=None,
        environment=Environment.PRODUCTION,
        api_key="production-key",
        allow_unauthenticated=False,
    )
    client = _client(_artifacts(prepared_training_data), settings)

    assert client.get(
        "/api/v1/health", headers={"X-API-Key": "production-key"}
    ).status_code == 200
    assert client.get(
        "/api/v1/health", headers={"X-API-Key": "wrong-key"}
    ).status_code == 401
    missing = client.get("/api/v1/health")
    assert missing.status_code == 401
    assert missing.json()["detail"]["code"] == "unauthorized"


def test_development_mode_requires_explicit_unauthenticated_opt_in(
    prepared_training_data: dict[str, Any]
) -> None:
    """Development can opt out of auth, but the opt-in is explicit."""
    artifacts = _artifacts(prepared_training_data)
    allowed = _client(
        artifacts,
        Settings(
            _env_file=None,
            environment=Environment.DEVELOPMENT,
            api_key=None,
            allow_unauthenticated=True,
        ),
    )
    denied = _client(
        artifacts,
        Settings(
            _env_file=None,
            environment=Environment.DEVELOPMENT,
            api_key=None,
            allow_unauthenticated=False,
        ),
    )

    assert allowed.get("/api/v1/health").status_code == 200
    assert denied.get("/api/v1/health").status_code == 401


def test_default_settings_require_authentication(
    prepared_training_data: dict[str, Any],
) -> None:
    """Secure-by-default: no key and no opt-in rejects unauthenticated calls."""
    settings = Settings(_env_file=None)
    assert settings.allow_unauthenticated is False

    client = _client(_artifacts(prepared_training_data), settings)

    assert client.get("/api/v1/health").status_code == 401


def test_production_rejects_unauthenticated_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production refuses to start even when a key and the opt-in coexist."""
    monkeypatch.delenv("SMARTPREDICT_API_KEY", raising=False)
    monkeypatch.delenv("SMARTPREDICT_ALLOW_UNAUTHENTICATED", raising=False)

    with pytest.raises(
        ValidationError, match="ALLOW_UNAUTHENTICATED cannot be true"
    ):
        Settings(
            _env_file=None,
            environment=Environment.PRODUCTION,
            api_key="production-key",
            allow_unauthenticated=True,
        )
