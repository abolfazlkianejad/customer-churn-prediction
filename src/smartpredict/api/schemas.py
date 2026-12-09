"""Request and response contracts for the prediction API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class BatchPredictionRequest(BaseModel):
    """A batch of raw customer records requiring predictions."""

    records: list[dict[str, Any]] = Field(min_length=1)


class PredictionResponse(BaseModel):
    """Prediction output shared by single and batch endpoints."""

    labels: list[int]
    probabilities: list[float] | None = None
    feature_names: list[str]
    customer_ids: list[str] = Field(default_factory=list)
    n_records: int
    threshold: float = 0.5


class HealthResponse(BaseModel):
    """Readiness information for the serving process."""

    status: Literal["ok", "degraded"]
    artifacts_ready: bool
    model_loaded: bool
    preprocessor_loaded: bool
    model_name: str


class ModelInfoResponse(BaseModel):
    """Metadata for the currently loaded model bundle."""

    selected_model: str
    feature_count: int
    feature_names: list[str]
    decision_threshold: float = 0.5
    metadata: dict[str, Any]


class NumericRange(BaseModel):
    """Inclusive numeric range for a raw input field."""

    minimum: float
    maximum: float


class SchemaField(BaseModel):
    """One raw customer input field in the public schema."""

    name: str
    data_type: Literal["numeric", "categorical", "identifier", "target"]
    required: bool
    model_input: bool
    allowed_values: list[str] | None = None
    numeric_range: NumericRange | None = None
    # No safe default is configured in the current source; do not invent one.
    safe_default: str | float | int | bool | None = None


class SchemaResponse(BaseModel):
    """Read-only raw customer input schema for constructing a prediction form."""

    schema_version: Literal["1.0"] = "1.0"
    id_column: str
    target_column: str
    target_required: bool = False
    positive_label: str
    negative_label: str
    feature_names: list[str]
    required_fields: list[str]
    optional_fields: list[str]
    fields: list[SchemaField]
    extra_fields_ignored: bool = True


class LimitsResponse(BaseModel):
    """Safe public operational limits for API clients."""

    max_batch_records: int
    max_request_bytes: int
    batch_enabled: bool
    supported_prediction_modes: list[Literal["single", "batch"]]


class StatusResponse(BaseModel):
    """Lightweight liveness response that does not load model artifacts."""

    service: Literal["smartpredict"] = "smartpredict"
    checked_at: str


class ErrorDetail(BaseModel):
    """Machine-readable error data returned in the ``detail`` field."""

    code: str
    message: str
    errors: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Uniform error payload shared by every failure status."""

    detail: ErrorDetail
