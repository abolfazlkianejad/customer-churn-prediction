"""HTTP contract tests for the SmartPredict inference API."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from smartpredict.api.app import create_app
from smartpredict.api.dependencies import ModelArtifacts, get_artifacts
from smartpredict.api.routes import endpoints
from smartpredict.config.schema import CandidateModelConfig
from smartpredict.config.settings import Settings
from smartpredict.core.exceptions import ArtifactError, PredictionError
from smartpredict.core.logging import JsonFormatter
from smartpredict.features.preprocessor import prepare_features_frame
from smartpredict.models.training import TrainingService


def _artifacts(prepared_training_data: dict[str, Any]) -> ModelArtifacts:
    """Build in-memory artifacts from synthetic training data."""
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
    preprocessor = prepared_training_data["preprocessor"]
    feature_names = tuple(
        str(name) for name in preprocessor.get_feature_names_out()
    )
    return ModelArtifacts(
        spec=spec,
        preprocessor=preprocessor,
        model=trained.model,
        metadata={"model": {"selected": "xgboost", "parameters": {}}},
        feature_names=feature_names,
        selected_model="xgboost",
    )


def _raw_records(frame: pd.DataFrame, count: int) -> list[dict[str, Any]]:
    """Convert synthetic rows into JSON-native request dictionaries."""
    return json.loads(frame.head(count).to_json(orient="records"))


@pytest.fixture()
def client(
    prepared_training_data: dict[str, Any], settings: Settings
) -> Iterator[TestClient]:
    """Create an API client backed by synthetic artifacts."""
    artifacts = _artifacts(prepared_training_data)
    app = create_app(settings=settings)
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_health_reports_loaded_artifacts(client: TestClient) -> None:
    """Health checks report readiness without triggering a prediction."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["artifacts_ready"] is True
    assert payload["model_name"] == "xgboost"


def test_single_prediction_returns_valid_output(
    client: TestClient, prepared_training_data: dict[str, Any]
) -> None:
    """A raw customer record produces one label and one probability."""
    record = _raw_records(prepared_training_data["split"].validation, 1)[0]
    response = client.post("/api/v1/predict", json=record)

    assert response.status_code == 200
    payload = response.json()
    assert payload["n_records"] == 1
    assert len(payload["labels"]) == 1
    assert payload["labels"][0] in (0, 1)
    assert payload["probabilities"] is not None
    assert len(payload["probabilities"]) == 1
    assert 0.0 <= payload["probabilities"][0] <= 1.0
    assert len(payload["feature_names"]) > 0
    assert not any(
        name.startswith("customerID") for name in payload["feature_names"]
    )


def test_batch_prediction_preserves_record_order(
    client: TestClient, prepared_training_data: dict[str, Any]
) -> None:
    """Batch requests return one prediction per input row."""
    records = _raw_records(prepared_training_data["split"].validation, 3)
    response = client.post("/api/v1/predict/batch", json={"records": records})

    assert response.status_code == 200
    payload = response.json()
    assert payload["n_records"] == 3
    assert len(payload["labels"]) == 3
    assert payload["customer_ids"] == [record["customerID"] for record in records]


def test_invalid_feature_domain_returns_bad_request(
    client: TestClient, prepared_training_data: dict[str, Any]
) -> None:
    """Invalid raw values are rejected by prediction validation."""
    record = _raw_records(prepared_training_data["split"].validation, 1)[0]
    record["InternetService"] = "Satellite"

    response = client.post("/api/v1/predict", json=record)

    assert response.status_code == 400
    assert "failed validation" in response.json()["detail"]


def test_prediction_uses_saved_non_default_threshold(
    prepared_training_data: dict[str, Any], settings: Settings
) -> None:
    """A saved threshold changes labels while probabilities remain unchanged."""
    spec = prepared_training_data["spec"]
    artifacts = _artifacts(prepared_training_data)
    validation = prepared_training_data["split"].validation
    features = artifacts.preprocessor.transform(
        prepare_features_frame(validation, spec)
    )
    probabilities = np.asarray(artifacts.model.predict_proba(features)[:, 1])
    unique_scores = np.unique(probabilities)
    candidates = (unique_scores[:-1] + unique_scores[1:]) / 2

    chosen: float | None = None
    flipped_index: int | None = None
    for candidate in candidates:
        flips = np.flatnonzero((probabilities >= 0.5) != (probabilities >= candidate))
        if flips.size > 0:
            chosen = float(candidate)
            flipped_index = int(flips[0])
            break
    assert chosen is not None and flipped_index is not None

    artifacts = replace(artifacts, threshold=chosen)
    app = create_app(settings=settings)
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    record = _raw_records(validation.iloc[[flipped_index]], 1)[0]
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post("/api/v1/predict", json=record)

    assert response.status_code == 200
    payload = response.json()
    expected = int(probabilities[flipped_index] >= chosen)
    assert payload["threshold"] == pytest.approx(chosen)
    assert payload["labels"][0] == expected
    assert payload["labels"][0] != int(probabilities[flipped_index] >= 0.5)
    assert payload["probabilities"][0] == pytest.approx(probabilities[flipped_index])


def test_model_info_returns_metadata_and_features(client: TestClient) -> None:
    """Model info exposes the loaded artifact contract."""
    response = client.get("/api/v1/model/info")

    assert response.status_code == 200
    payload = response.json()
    assert payload["selected_model"] == "xgboost"
    assert payload["feature_count"] == len(payload["feature_names"])
    assert payload["metadata"]["model"]["selected"] == "xgboost"


def test_missing_artifacts_return_service_unavailable(settings: Settings) -> None:
    """An unavailable model bundle is reported distinctly from bad input."""

    def missing_artifacts() -> ModelArtifacts:
        """Simulate a missing saved artifact during dependency resolution."""
        msg = "model bundle missing"
        raise ArtifactError(msg)

    app = create_app(settings=settings)
    app.dependency_overrides[get_artifacts] = missing_artifacts
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "model bundle missing"


def test_api_prefix_is_configurable(
    prepared_training_data: dict[str, Any]
) -> None:
    """Routes are mounted below the configured API prefix."""
    artifacts = _artifacts(prepared_training_data)
    app = create_app(settings=Settings(_env_file=None, api_prefix="/v2"))
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/v2/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 404


@pytest.mark.parametrize("invalid_index", [0, 1, 2])
def test_batch_unknown_gender_rejects_entire_batch_without_partial_output(
    prepared_training_data: dict[str, Any], invalid_index: int
) -> None:
    """Unknown gender rejects the whole batch at any position, never partial output."""
    artifacts = _artifacts(prepared_training_data)
    app = create_app(
        settings=Settings(_env_file=None, allow_unauthenticated=True)
    )
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    records = _raw_records(prepared_training_data["split"].validation, 3)
    records[invalid_index]["gender"] = "Unknown"

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/predict/batch", json={"records": records}
        )

    assert response.status_code == 400
    payload = response.json()
    assert payload["detail"]["code"] == "validation_failed"
    assert set(payload) == {"detail"}
    for field in (
        "labels",
        "probabilities",
        "customer_ids",
        "n_records",
        "threshold",
    ):
        assert field not in payload


@pytest.mark.parametrize("gender", ["Female", "Male"])
def test_batch_accepts_valid_gender_values(
    client: TestClient, prepared_training_data: dict[str, Any], gender: str
) -> None:
    """Known gender values continue to produce a valid batch prediction."""
    record = _raw_records(prepared_training_data["split"].validation, 1)[0]
    record["gender"] = gender

    response = client.post(
        "/api/v1/predict/batch", json={"records": [record]}
    )

    assert response.status_code == 200
    assert response.json()["n_records"] == 1


def test_generic_prediction_error_stays_500_and_logs_original_exception(
    prepared_training_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Generic inference failures stay safe HTTP 500 and retain original logs."""
    artifacts = _artifacts(prepared_training_data)
    app = create_app(
        settings=Settings(_env_file=None, allow_unauthenticated=True)
    )
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    record = _raw_records(prepared_training_data["split"].validation, 1)[0]

    def failing_prediction(*args: object, **kwargs: object) -> None:
        msg = "synthetic boom"
        raise PredictionError(msg)

    monkeypatch.setattr(endpoints, "predict_from_raw", failing_prediction)

    with (
        caplog.at_level(logging.ERROR, logger="smartpredict.api.app"),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        response = client.post(
            "/api/v1/predict/batch", json={"records": [record]}
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": {
            "code": "internal_error",
            "message": "Internal application error.",
        }
    }
    assert "synthetic boom" not in response.text
    assert "Traceback" not in response.text

    log_records = [
        log_record
        for log_record in caplog.records
        if log_record.name == "smartpredict.api.app"
        and log_record.getMessage().startswith("Unhandled application error at ")
    ]
    assert log_records
    log_record = log_records[0]
    assert log_record.exc_info is not None
    exception_type, exception, traceback = log_record.exc_info
    assert exception_type is PredictionError
    assert isinstance(exception, PredictionError)
    assert str(exception) == "synthetic boom"
    assert traceback is not None

    rendered = logging.Formatter().formatException(log_record.exc_info)
    assert "PredictionError" in rendered
    assert "synthetic boom" in rendered
    assert "Traceback (most recent call last)" in rendered
    assert "NoneType: None" not in rendered

    json_payload = json.loads(JsonFormatter().format(log_record))
    assert json_payload["exception"] == rendered
    assert "NoneType: None" not in json_payload["exception"]


DISCOVERY_PATHS = (
    "/api/v1/schema",
    "/api/v1/limits",
    "/api/v1/status",
)

DISCOVERY_RESPONSE_MODELS = {
    "/api/v1/schema": "SchemaResponse",
    "/api/v1/limits": "LimitsResponse",
    "/api/v1/status": "StatusResponse",
}


def test_discovery_endpoints_are_registered_and_openapi_documented() -> None:
    """All discovery routes are registered with their declared response models."""
    app = create_app(
        settings=Settings(_env_file=None, allow_unauthenticated=True)
    )
    paths = app.openapi()["paths"]

    for path in DISCOVERY_PATHS:
        assert path in paths
        operation = paths[path]["get"]
        schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
        expected_ref = f"#/components/schemas/{DISCOVERY_RESPONSE_MODELS[path]}"
        assert schema["$ref"] == expected_ref


def test_discovery_schema_returns_public_input_contract(
    prepared_training_data: dict[str, Any],
) -> None:
    """Schema exposes form-ready raw inputs without artifacts, secrets, or paths."""
    artifacts = _artifacts(prepared_training_data)
    app = create_app(
        settings=Settings(_env_file=None, allow_unauthenticated=True)
    )
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/api/v1/schema")

    assert response.status_code == 200
    payload = response.json()
    spec = artifacts.spec
    assert payload["schema_version"] == "1.0"
    assert payload["id_column"] == spec.id_column
    assert payload["target_column"] == spec.target_column
    assert payload["target_required"] is False
    assert payload["positive_label"] == spec.positive_label
    assert payload["negative_label"] == spec.negative_label
    assert payload["required_fields"] == [
        name for name in spec.expected_columns if name != spec.target_column
    ]
    assert payload["optional_fields"] == [spec.target_column]
    assert set(payload["feature_names"]) == set(
        spec.numeric_columns + spec.categorical_columns
    )
    assert len(payload["fields"]) == len(spec.expected_columns)
    assert all(field["safe_default"] is None for field in payload["fields"])
    serialized = json.dumps(payload)
    for forbidden in ("api_key", "raw_path", "artifacts", "preprocessor", "secret"):
        assert forbidden not in serialized


def test_discovery_limits_returns_public_runtime_limits() -> None:
    """Limits are derived from active settings and hide internals."""
    app = create_app(
        settings=Settings(
            _env_file=None,
            allow_unauthenticated=True,
            max_batch_records=7,
            max_request_bytes=2048,
        )
    )
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/api/v1/limits")

    assert response.status_code == 200
    assert response.json() == {
        "max_batch_records": 7,
        "max_request_bytes": 2048,
        "batch_enabled": True,
        "supported_prediction_modes": ["single", "batch"],
    }


def test_discovery_status_returns_public_lightweight_status_without_artifacts() -> None:
    """Status is documented, requires no model artifacts, and exposes no internals."""
    app = create_app(
        settings=Settings(_env_file=None, allow_unauthenticated=True)
    )
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/api/v1/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "smartpredict"
    assert isinstance(payload["checked_at"], str)
    assert set(payload) == {"service", "checked_at"}


@pytest.mark.parametrize("path", DISCOVERY_PATHS)
def test_discovery_endpoints_preserve_authentication(
    path: str,
    prepared_training_data: dict[str, Any],
) -> None:
    """Missing and invalid keys are rejected; a valid key is accepted."""
    artifacts = _artifacts(prepared_training_data)
    app = create_app(
        settings=Settings(
            _env_file=None,
            api_key="test-key",
            allow_unauthenticated=False,
        )
    )
    app.dependency_overrides[get_artifacts] = lambda: artifacts
    client = TestClient(app, raise_server_exceptions=False)

    assert client.get(path).status_code == 401
    assert (
        client.get(path, headers={"X-API-Key": "wrong-key"}).status_code == 401
    )
    assert client.get(path, headers={"X-API-Key": "test-key"}).status_code == 200
