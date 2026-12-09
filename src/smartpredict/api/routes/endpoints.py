"""Health, prediction, and model-information endpoints."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends

from smartpredict.api.dependencies import ModelArtifacts, get_artifacts
from smartpredict.api.schemas import (
    BatchPredictionRequest,
    HealthResponse,
    LimitsResponse,
    ModelInfoResponse,
    NumericRange,
    PredictionResponse,
    SchemaField,
    SchemaResponse,
    StatusResponse,
)
from smartpredict.config.schema import DatasetSpec
from smartpredict.config.settings import Settings, get_settings
from smartpredict.core.exceptions import PredictionValidationError
from smartpredict.data.schema import DatasetSchema
from smartpredict.models.inference import InferenceResult, predict_from_raw

router = APIRouter()

_PATH_KEY_PARTS = ("path", "dir", "root", "file")
_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_PATH_SEPARATORS = re.compile(r"[\\/]+")
_PUBLIC_METADATA_SECTIONS = (
    "schema_version",
    "artifact_bundle_schema_version",
    "experiment",
    "model",
    "selection",
    "dataset",
    "data_sizes",
    "features",
    "final_test",
    "decision_threshold",
    "generalization",
    "trained_at",
    "software_versions",
    "runtime_contract",
)
_PUBLIC_DATASET_FIELDS = (
    "name",
    "fingerprint_sha256",
    "dimensions",
    "target_column",
    "positive_label",
    "negative_label",
)


def _redact_path(value: str) -> str:
    """Return a basename for values that look like filesystem paths."""
    if (
        _WINDOWS_PATH.match(value)
        or value.startswith(("/", "\\"))
        or "\\" in value
    ):
        parts = [part for part in _PATH_SEPARATORS.split(value.rstrip("\\/")) if part]
        return parts[-1] if parts else "[redacted]"
    return value


def _sanitize_metadata(value: Any, *, key: str = "") -> Any:
    """Remove internal filesystem locations from metadata responses."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for child_key, child_value in value.items():
            normalized_key = str(child_key)
            if any(part in normalized_key.lower() for part in _PATH_KEY_PARTS):
                if isinstance(child_value, str):
                    result[child_key] = _redact_path(child_value)
                else:
                    result[child_key] = _sanitize_metadata(
                        child_value, key=normalized_key
                    )
            else:
                result[child_key] = _sanitize_metadata(
                    child_value, key=normalized_key
                )
        return result
    if isinstance(value, list):
        return [_sanitize_metadata(item, key=key) for item in value]
    if isinstance(value, str):
        return _redact_path(value)
    return value


def _public_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return only the documented, non-sensitive metadata projection."""
    projected: dict[str, Any] = {
        key: metadata[key]
        for key in _PUBLIC_METADATA_SECTIONS
        if key in metadata
    }
    dataset = projected.get("dataset")
    if isinstance(dataset, dict):
        projected["dataset"] = {
            key: dataset[key]
            for key in _PUBLIC_DATASET_FIELDS
            if key in dataset
        }
    sanitized = _sanitize_metadata(projected)
    return sanitized if isinstance(sanitized, dict) else {}


def _schema_field(name: str, schema: DatasetSchema) -> SchemaField:
    """Build one public field without exposing internal training artifacts."""
    declared_type = schema.declared_type(name)
    data_type = cast(
        Literal["numeric", "categorical", "identifier", "target"], declared_type
    )
    allowed_values: list[str] | None = None
    if name == schema.target_column:
        allowed_values = [schema.positive_label, schema.negative_label]
    elif name in schema.allowed_categories:
        allowed_values = list(schema.allowed_categories[name])

    numeric_range: NumericRange | None = None
    if name in schema.numeric_ranges:
        lower, upper = schema.numeric_ranges[name]
        numeric_range = NumericRange(minimum=lower, maximum=upper)

    return SchemaField(
        name=name,
        data_type=data_type,
        required=name != schema.target_column,
        model_input=declared_type in {"numeric", "categorical"},
        allowed_values=allowed_values,
        numeric_range=numeric_range,
        safe_default=None,
    )


def _schema_response(spec: DatasetSpec) -> SchemaResponse:
    """Derive a read-only public schema from the loaded dataset contract."""
    schema = DatasetSchema.from_spec(spec)
    target = schema.target_column
    identifier = schema.id_column
    fields = [_schema_field(name, schema) for name in schema.expected_columns]
    required_fields = [name for name in schema.expected_columns if name != target]
    model_inputs = set(schema.numeric_columns) | set(schema.categorical_columns)
    feature_names = [name for name in schema.expected_columns if name in model_inputs]
    return SchemaResponse(
        id_column=identifier,
        target_column=target,
        target_required=False,
        positive_label=schema.positive_label,
        negative_label=schema.negative_label,
        feature_names=feature_names,
        required_fields=required_fields,
        optional_fields=[target],
        fields=fields,
        extra_fields_ignored=True,
    )


def _response(
    result: InferenceResult, customer_ids: list[str]
) -> PredictionResponse:
    """Convert an inference result into the JSON response model."""
    return PredictionResponse(
        labels=[int(label) for label in result.labels],
        probabilities=(
            [float(value) for value in result.probabilities]
            if result.probabilities is not None
            else None
        ),
        feature_names=list(result.feature_names),
        customer_ids=customer_ids,
        n_records=result.n_records,
        threshold=result.threshold,
    )


@router.get("/health", response_model=HealthResponse)
def health(
    artifacts: Annotated[ModelArtifacts, Depends(get_artifacts)],
) -> HealthResponse:
    """Report whether saved artifacts are available for prediction."""
    model_loaded = artifacts.model is not None
    preprocessor_loaded = artifacts.preprocessor is not None
    ready = model_loaded and preprocessor_loaded
    return HealthResponse(
        status="ok" if ready else "degraded",
        artifacts_ready=ready,
        model_loaded=model_loaded,
        preprocessor_loaded=preprocessor_loaded,
        model_name=artifacts.selected_model,
    )


@router.get("/schema", response_model=SchemaResponse)
def input_schema(
    artifacts: Annotated[ModelArtifacts, Depends(get_artifacts)],
) -> SchemaResponse:
    """Return a read-only raw customer input schema for building a form."""
    return _schema_response(artifacts.spec)


@router.get("/limits", response_model=LimitsResponse)
def runtime_limits(
    settings: Annotated[Settings, Depends(get_settings)],
) -> LimitsResponse:
    """Return safe public operational limits without secrets or internal paths."""
    batch_enabled = settings.max_batch_records > 0
    modes: list[Literal["single", "batch"]] = ["single"]
    if batch_enabled:
        modes.append("batch")
    return LimitsResponse(
        max_batch_records=settings.max_batch_records,
        max_request_bytes=settings.max_request_bytes,
        batch_enabled=batch_enabled,
        supported_prediction_modes=modes,
    )


@router.post("/predict", response_model=PredictionResponse)
def predict(
    record: dict[str, Any],
    artifacts: Annotated[ModelArtifacts, Depends(get_artifacts)],
) -> PredictionResponse:
    """Predict churn for one raw customer record."""
    result = predict_from_raw(
        [record],
        artifacts.spec,
        artifacts.preprocessor,
        artifacts.model,
        artifacts.threshold,
    )
    customer_id = str(record.get(artifacts.spec.id_column, ""))
    return _response(result, [customer_id])


@router.post("/predict/batch", response_model=PredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    artifacts: Annotated[ModelArtifacts, Depends(get_artifacts)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> PredictionResponse:
    """Predict churn for several raw customer records in one request."""
    if len(payload.records) > settings.max_batch_records:
        msg = (
            f"Batch contains {len(payload.records)} records; the configured "
            f"maximum is {settings.max_batch_records}."
        )
        raise PredictionValidationError(msg)
    result = predict_from_raw(
        payload.records,
        artifacts.spec,
        artifacts.preprocessor,
        artifacts.model,
        artifacts.threshold,
    )
    customer_ids = [
        str(record.get(artifacts.spec.id_column, "")) for record in payload.records
    ]
    return _response(result, customer_ids)


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(
    artifacts: Annotated[ModelArtifacts, Depends(get_artifacts)],
) -> ModelInfoResponse:
    """Describe the loaded model and its transformed feature contract."""
    return ModelInfoResponse(
        selected_model=artifacts.selected_model,
        feature_count=len(artifacts.feature_names),
        feature_names=list(artifacts.feature_names),
        decision_threshold=artifacts.threshold,
        metadata=_public_metadata(artifacts.metadata),
    )


@router.get("/status", response_model=StatusResponse)
def service_status() -> StatusResponse:
    """Return a lightweight timestamp without loading model artifacts."""
    return StatusResponse(checked_at=datetime.now(tz=UTC).isoformat())
