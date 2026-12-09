"""Typed HTTPX client for the SmartPredict FastAPI boundary.

The dashboard never imports SmartPredict model code or reads model artifacts.
All inference passes through this client to FastAPI. API keys are kept in the
client header only and are never included in responses, errors, or logs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import httpx

SchemaDataType = Literal["numeric", "categorical", "identifier", "target"]
PredictionMode = Literal["single", "batch"]
JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


class NumericRange(TypedDict):
    """Inclusive range for a numeric raw field."""

    minimum: float
    maximum: float


class SchemaField(TypedDict, total=False):
    """One raw customer field returned by ``GET /schema``."""

    name: str
    data_type: SchemaDataType
    required: bool
    model_input: bool
    allowed_values: list[str] | None
    numeric_range: NumericRange | None
    safe_default: str | float | int | bool | None


class SchemaResponse(TypedDict, total=False):
    """Raw inference schema returned by ``GET /schema``."""

    schema_version: str
    id_column: str
    target_column: str
    target_required: bool
    positive_label: str
    negative_label: str
    feature_names: list[str]
    required_fields: list[str]
    optional_fields: list[str]
    fields: list[SchemaField]
    extra_fields_ignored: bool


class HealthResponse(TypedDict, total=False):
    """Readiness response returned by ``GET /health``."""

    status: Literal["ok", "degraded"]
    artifacts_ready: bool
    model_loaded: bool
    preprocessor_loaded: bool
    model_name: str


class StatusResponse(TypedDict, total=False):
    """Lightweight status returned by ``GET /status``."""

    service: str
    checked_at: str


class LimitsResponse(TypedDict, total=False):
    """Safe operational limits returned by ``GET /limits``."""

    max_batch_records: int
    max_request_bytes: int
    batch_enabled: bool
    supported_prediction_modes: list[PredictionMode]


class ModelInfoResponse(TypedDict, total=False):
    """Model information returned by ``GET /model/info``."""

    selected_model: str
    feature_count: int
    feature_names: list[str]
    decision_threshold: float
    metadata: dict[str, Any]


class PredictionResponse(TypedDict, total=False):
    """Prediction output shared by ``POST /predict`` and ``POST /predict/batch``."""

    labels: list[int]
    probabilities: list[float] | None
    feature_names: list[str]
    customer_ids: list[str]
    n_records: int
    threshold: float


class SmartPredictApiError(RuntimeError):
    """Sanitized API failure safe to display in the UI."""

    def __init__(
        self,
        *,
        status_code: int | None,
        code: str,
        message: str,
        method: str | None = None,
        path: str | None = None,
        errors: list[dict[str, Any]] | None = None,
    ) -> None:
        """Store only safe public error fields."""
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.method = method
        self.path = path
        self.errors = errors or []

    def __str__(self) -> str:
        """Return a concise message without secrets or raw server details."""
        if self.status_code is None:
            return self.message
        return f"HTTP {self.status_code} ({self.code}): {self.message}"


@dataclass(frozen=True, slots=True)
class ApiClientConfig:
    """HTTPX client configuration; the API key is excluded from repr."""

    base_url: str
    api_key: str = field(repr=False)
    api_key_header: str = "X-API-Key"
    connect_timeout: float = 5.0
    read_timeout: float = 30.0

    @property
    def api_root(self) -> str:
        """Return base URL with optional ``/api/v1`` prefix normalized."""
        return self.base_url.rstrip("/")


def redact_secrets(text: str, secrets: list[str] | None = None) -> str:
    """Replace configured secrets in arbitrary error text."""
    redacted = text
    for secret in secrets or []:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _json_safe(value: Any) -> JsonValue:  # noqa: ANN401
    """Convert common values to strict JSON without NaN/Infinity."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else ""
    if isinstance(value, str):
        return value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:  # noqa: BLE001 - JSON serialization is best-effort
            return str(value)
    return str(value)


def serialized_request_size(body: Mapping[str, Any]) -> int:
    """Return UTF-8 size of the exact compact JSON body sent by HTTPX."""
    return len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())


def serialize_batch_request(records: list[dict[str, Any]]) -> bytes:
    """Serialize exactly ``{"records": [...]}`` as strict compact JSON."""
    safe_records = [
        {str(key): _json_safe(value) for key, value in record.items()}
        for record in records
    ]
    body = {"records": safe_records}
    return json.dumps(
        body,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


class SmartPredictApiClient:
    """Reusable typed HTTPX client for the SmartPredict API."""

    def __init__(
        self,
        config: ApiClientConfig,
        *,
        api_prefix: str = "/api/v1",
        transport: httpx.BaseTransport | None = None,
        verify_tls: bool = True,
    ) -> None:
        """Create a reusable HTTPX client with fixed auth and timeouts."""
        self._api_key = config.api_key
        self._api_key_header = config.api_key_header
        self._api_prefix = api_prefix.rstrip("/")
        timeout = httpx.Timeout(
            connect=config.connect_timeout,
            read=config.read_timeout,
            write=config.read_timeout,
            pool=config.connect_timeout,
        )
        self._client = httpx.Client(
            base_url=config.api_root,
            headers={config.api_key_header: config.api_key},
            timeout=timeout,
            follow_redirects=False,
            verify=verify_tls,
            transport=transport,
        )

    def __repr__(self) -> str:
        """Avoid leaking configuration or secrets in representations."""
        return "SmartPredictApiClient(<redacted>)"

    def close(self) -> None:
        """Close the underlying reusable HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> SmartPredictApiClient:
        """Return self for context-manager use."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the client on context-manager exit."""
        self.close()

    def _path(self, route: str) -> str:
        """Join API prefix and route without exposing credentials in URLs."""
        return f"{self._api_prefix}/{route.lstrip('/')}"

    def _request_json(
        self,
        method: str,
        route: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Perform one request and return a JSON object or raise safe error."""
        path = self._path(route)
        try:
            response = self._client.request(
                method,
                path,
                json=json_body,
                content=content,
                headers=headers,
            )
        except httpx.TimeoutException:
            raise SmartPredictApiError(
                status_code=None,
                code="timeout",
                message=(
                    "The SmartPredict API request timed out. "
                    "Check backend availability and retry."
                ),
                method=method,
                path=path,
            ) from None
        except httpx.ConnectError:
            raise SmartPredictApiError(
                status_code=None,
                code="connection_error",
                message=(
                    "Could not connect to the SmartPredict API. "
                    "Check that FastAPI is running."
                ),
                method=method,
                path=path,
            ) from None
        except httpx.HTTPError:
            raise SmartPredictApiError(
                status_code=None,
                code="http_error",
                message="The SmartPredict API request failed.",
                method=method,
                path=path,
            ) from None

        if response.status_code >= 400:
            raise self._http_error(response, method=method, path=path)

        try:
            payload = response.json()
        except ValueError:
            raise SmartPredictApiError(
                status_code=response.status_code,
                code="invalid_response",
                message="The SmartPredict API returned invalid JSON.",
                method=method,
                path=path,
            ) from None
        if not isinstance(payload, dict):
            raise SmartPredictApiError(
                status_code=response.status_code,
                code="invalid_response",
                message="The SmartPredict API returned an invalid response.",
                method=method,
                path=path,
            )
        return payload

    def _http_error(
        self, response: httpx.Response, *, method: str, path: str
    ) -> SmartPredictApiError:
        """Parse the actual structured error envelope without leaking internals."""
        code = "http_error"
        message = "The SmartPredict API request failed."
        errors: list[dict[str, Any]] = []
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            detail = payload.get("detail")
            if isinstance(detail, dict):
                code = str(detail.get("code") or code)
                message = str(detail.get("message") or message)
                raw_errors = detail.get("errors")
                if isinstance(raw_errors, list):
                    errors = [e for e in raw_errors if isinstance(e, dict)]
        # Never return raw response bodies or server text; sanitize our chosen text.
        message = redact_secrets(message, [self._api_key])[:500]
        code = redact_secrets(code, [self._api_key])[:100]
        if response.status_code in {401, 403}:
            code = "unauthorized" if response.status_code == 401 else "forbidden"
            message = "Authentication failed. Check server-side API key configuration."
        return SmartPredictApiError(
            status_code=response.status_code,
            code=code,
            message=message,
            method=method,
            path=path,
            errors=errors,
        )

    def get_health(self) -> HealthResponse:
        """Return ``GET /health`` readiness information."""
        return self._request_json("GET", "/health")  # type: ignore[return-value]

    def get_status(self) -> StatusResponse:
        """Return ``GET /status`` lightweight service status."""
        return self._request_json("GET", "/status")  # type: ignore[return-value]

    def get_schema(self) -> SchemaResponse:
        """Return ``GET /schema`` raw inference schema."""
        return self._request_json("GET", "/schema")  # type: ignore[return-value]

    def get_limits(self) -> LimitsResponse:
        """Return ``GET /limits`` safe public operational limits."""
        return self._request_json("GET", "/limits")  # type: ignore[return-value]

    def get_model_info(self) -> ModelInfoResponse:
        """Return ``GET /model/info`` safe model metadata."""
        return self._request_json("GET", "/model/info")  # type: ignore[return-value]

    def predict(self, record: Mapping[str, Any]) -> PredictionResponse:
        """Return ``POST /predict`` for one raw customer record."""
        return self._request_json("POST", "/predict", json_body=record)  # type: ignore[return-value]

    def predict_batch(self, records: list[dict[str, Any]]) -> PredictionResponse:
        """Return ``POST /predict/batch`` for one JSON batch; never partial-success."""
        return self._request_json(
            "POST",
            "/predict/batch",
            content=serialize_batch_request(records),
            headers={"Content-Type": "application/json"},
        )  # type: ignore[return-value]
