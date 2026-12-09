"""Tests for raw-schema, runtime-limit, and status discovery endpoints."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from smartpredict.api.app import create_app
from smartpredict.api.dependencies import ModelArtifacts, get_artifacts
from smartpredict.config.settings import Settings


def _artifacts(prepared_training_data: dict[str, Any]) -> ModelArtifacts:
    """Build schema-only artifacts without touching training data."""
    spec = prepared_training_data["spec"]
    preprocessor = prepared_training_data["preprocessor"]
    return ModelArtifacts(
        spec=spec,
        preprocessor=preprocessor,
        model=DummyClassifier(strategy="most_frequent"),
        metadata={},
        feature_names=tuple(str(name) for name in preprocessor.get_feature_names_out()),
        selected_model="xgboost",
        threshold=0.46,
    )


def _client(
    artifacts: ModelArtifacts | None = None,
    settings: Settings | None = None,
) -> TestClient:
    """Build a test client without running artifact-warming lifespan hooks."""
    effective = settings or Settings(_env_file=None, allow_unauthenticated=True)
    app = create_app(settings=effective)
    if artifacts is not None:
        app.dependency_overrides[get_artifacts] = lambda: artifacts
    return TestClient(app, raise_server_exceptions=False)


def test_schema_returns_explicit_read_only_response(
    prepared_training_data: dict[str, Any],
) -> None:
    """The schema endpoint returns form-ready fields, not artifact internals."""
    response = _client(_artifacts(prepared_training_data)).get("/api/v1/schema")

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "1.0"
    assert payload["id_column"] == "customerID"
    assert payload["target_column"] == "Churn"
    assert payload["target_required"] is False
    assert payload["positive_label"] == "Yes"
    assert payload["negative_label"] == "No"
    assert payload["extra_fields_ignored"] is True
    assert payload["optional_fields"] == ["Churn"]
    assert payload["fields"]
    assert all(field["safe_default"] is None for field in payload["fields"])


def test_schema_matches_actual_model_input_contract(
    prepared_training_data: dict[str, Any],
) -> None:
    """Schema fields agree with DatasetSpec and the fitted preprocessor."""
    artifacts = _artifacts(prepared_training_data)
    spec = artifacts.spec
    response = _client(artifacts).get("/api/v1/schema")

    assert response.status_code == 200
    payload = response.json()
    required = [name for name in spec.expected_columns if name != spec.target_column]
    assert payload["required_fields"] == required
    assert payload["feature_names"] == [
        name
        for name in spec.expected_columns
        if name not in {spec.id_column, spec.target_column}
    ]
    assert {name for name in payload["feature_names"]} == set(
        spec.numeric_columns + spec.categorical_columns
    )
    assert len(payload["fields"]) == len(spec.expected_columns)

    by_name = {field["name"]: field for field in payload["fields"]}
    assert by_name[spec.id_column]["data_type"] == "identifier"
    assert by_name[spec.id_column]["model_input"] is False
    assert by_name[spec.id_column]["required"] is True
    assert by_name[spec.target_column]["data_type"] == "target"
    assert by_name[spec.target_column]["model_input"] is False
    assert by_name[spec.target_column]["required"] is False
    assert by_name[spec.target_column]["allowed_values"] == [
        spec.positive_label,
        spec.negative_label,
    ]

    for column in spec.numeric_columns:
        assert by_name[column]["data_type"] == "numeric"
        assert by_name[column]["model_input"] is True
        assert by_name[column]["required"] is True
    for column in spec.categorical_columns:
        assert by_name[column]["data_type"] == "categorical"
        assert by_name[column]["model_input"] is True
        assert by_name[column]["required"] is True
        if column in spec.allowed_categories:
            assert by_name[column]["allowed_values"] == list(
                spec.allowed_categories[column]
            )

    for column, (lower, upper) in spec.numeric_ranges.items():
        assert by_name[column]["numeric_range"] == {
            "minimum": lower,
            "maximum": upper,
        }

    preprocessor = artifacts.preprocessor
    numeric_transform = preprocessor.transformers_[0][2]
    categorical_transform = preprocessor.transformers_[1][2]
    assert set(payload["feature_names"]) == set(numeric_transform) | set(
        categorical_transform
    )


def test_schema_does_not_expose_paths_secrets_or_training_data(
    prepared_training_data: dict[str, Any],
) -> None:
    """The public schema contains no artifact locations or customer records."""
    response = _client(_artifacts(prepared_training_data)).get("/api/v1/schema")
    serialized = json.dumps(response.json())

    assert response.status_code == 200
    for forbidden in (
        "raw_path",
        "artifact_integrity",
        "artifacts_ready",
        "C:\\",
        "C:/",
        "/app/",
        "secret",
        "api_key",
        "preprocessor",
        "best_model",
        "training_data",
    ):
        assert forbidden not in serialized


def test_limits_match_active_settings_and_hide_internals() -> None:
    """Operational limits are derived from runtime settings, not hardcoded copies."""
    settings = Settings(
        _env_file=None,
        allow_unauthenticated=True,
        max_batch_records=7,
        max_request_bytes=2048,
    )
    response = _client(settings=settings).get("/api/v1/limits")

    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "max_batch_records": 7,
        "max_request_bytes": 2048,
        "batch_enabled": True,
        "supported_prediction_modes": ["single", "batch"],
    }
    serialized = json.dumps(payload)
    for forbidden in (
        "api_key",
        "allow_unauthenticated",
        "api_key_header",
        "models_dir",
        "reports_dir",
        "configs_dir",
        "artifacts_dir",
        "environment",
        "secret",
    ):
        assert forbidden not in serialized


def test_new_discovery_endpoints_preserve_authentication(
    prepared_training_data: dict[str, Any],
) -> None:
    """Schema and limits require the same API key policy as other routes."""
    settings = Settings(
        _env_file=None, api_key="top-secret", allow_unauthenticated=False
    )
    client = _client(_artifacts(prepared_training_data), settings)

    assert client.get("/api/v1/schema").status_code == 401
    assert client.get("/api/v1/limits").status_code == 401

    headers = {"X-API-Key": "top-secret"}
    assert client.get("/api/v1/schema", headers=headers).status_code == 200
    assert client.get("/api/v1/limits", headers=headers).status_code == 200


def test_status_is_documented_stable_and_does_not_load_artifacts() -> None:
    """The existing status route remains compatible and is formally documented."""
    client = _client(settings=Settings(_env_file=None, allow_unauthenticated=True))

    response = client.get("/api/v1/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "smartpredict"
    checked_at = datetime.fromisoformat(payload["checked_at"])
    assert checked_at.tzinfo is not None

    openapi = client.get("/openapi.json").json()
    assert "/api/v1/status" in openapi["paths"]
    assert (
        openapi["paths"]["/api/v1/status"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["$ref"]
        == "#/components/schemas/StatusResponse"
    )
    assert "/api/v1/schema" in openapi["paths"]
    assert (
        openapi["paths"]["/api/v1/schema"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["$ref"]
        == "#/components/schemas/SchemaResponse"
    )
    assert "/api/v1/limits" in openapi["paths"]
    assert (
        openapi["paths"]["/api/v1/limits"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["$ref"]
        == "#/components/schemas/LimitsResponse"
    )
