"""Overview page built from actual backend responses."""

from __future__ import annotations

from typing import Any

import streamlit as st
from dashboard.api_client import SmartPredictApiError
from dashboard.app import (
    get_api_client,
    project_description,
    render_configuration_error,
)
from dashboard.components.charts import render_evaluation_metrics
from dashboard.components.metrics import render_api_error
from dashboard.config import MissingConfigurationError
from dashboard.data import (
    cached_health,
    cached_limits,
    cached_model_info,
    cached_schema,
    cached_status,
)
from dashboard.formatting import format_number, format_threshold, unavailable


def main() -> None:
    """Render project, health, model, and limits with honest unavailable states."""
    st.title("SmartPredict Customer Churn")
    st.caption(
        "ML engineering dashboard · Streamlit → HTTPX → FastAPI → SmartPredict Core"
    )
    st.write(project_description())
    st.divider()

    try:
        client = get_api_client()
    except MissingConfigurationError as error:
        render_configuration_error(error)
        return

    with st.spinner("Checking SmartPredict API…"):
        health = _safe_read(lambda: cached_health(client))
        status = _safe_read(lambda: cached_status(client))
        model_info = _safe_read(lambda: cached_model_info(client))
        schema = _safe_read(lambda: cached_schema(client))
        limits = _safe_read(lambda: cached_limits(client))

    st.subheader("Service health")
    health_cols = st.columns(4)
    health_cols[0].metric("API health", _nested_value(health, "status", "Unavailable"))
    health_cols[1].metric(
        "Artifacts ready", _nested_value(health, "artifacts_ready", "Unavailable")
    )
    health_cols[2].metric(
        "Model loaded", _nested_value(health, "model_loaded", "Unavailable")
    )
    health_cols[3].metric(
        "Preprocessor loaded",
        _nested_value(health, "preprocessor_loaded", "Unavailable"),
    )

    if isinstance(health, SmartPredictApiError):
        render_api_error(health)
    if isinstance(status, SmartPredictApiError):
        render_api_error(status)
    else:
        st.caption(
            "GET /api/v1/status: "
            + _nested_value(status, "service", "smartpredict")
            + " · checked at "
            + _nested_value(status, "checked_at", "Unavailable")
        )

    st.subheader("Active model")
    if isinstance(model_info, SmartPredictApiError):
        render_api_error(model_info)
    else:
        _render_model_summary(model_info)

    st.subheader("Prediction contract")
    schema_cols = st.columns(4)
    schema_cols[0].metric(
        "Raw input fields",
        _nested_value(schema, "feature_names", length=..., default="Unavailable"),
    )
    schema_cols[1].metric(
        "Required fields",
        _nested_value(schema, "required_fields", length=..., default="Unavailable"),
    )
    schema_cols[2].metric(
        "Target required", _nested_value(schema, "target_required", "Unavailable")
    )
    schema_cols[3].metric(
        "Identifier", _nested_value(schema, "id_column", "Unavailable")
    )
    if isinstance(schema, SmartPredictApiError):
        render_api_error(schema)
    else:
        st.caption(
            "Raw schema source: GET /api/v1/schema. "
            "Optional target is not requested for prediction."
        )

    st.subheader("Operational limits")
    if isinstance(limits, SmartPredictApiError):
        render_api_error(limits)
    else:
        limit_cols = st.columns(4)
        limit_cols[0].metric(
            "Max batch records",
            _nested_value(limits, "max_batch_records", "Unavailable"),
        )
        limit_cols[1].metric(
            "Max request bytes",
            format_number(_nested_value(limits, "max_request_bytes", None)),
        )
        limit_cols[2].metric(
            "Batch enabled", _nested_value(limits, "batch_enabled", "Unavailable")
        )
        limit_cols[3].metric(
            "Supported modes",
            ", ".join(limits.get("supported_prediction_modes", [])) or "Unavailable",
        )
        st.caption(
            "Limits source: GET /api/v1/limits. "
            "CSV is parsed in Streamlit and sent as JSON chunks."
        )

    st.info(
        "Model quality metrics are shown only when returned by GET /api/v1/model/info. "
        "No SHAP visualization, public deployment, or fabricated metrics in this MVP."
    )


def _safe_read(reader: Any) -> Any:  # noqa: ANN401
    """Read a cached endpoint without failing the whole overview page."""
    try:
        return reader()
    except SmartPredictApiError as error:
        return error
    except Exception:  # noqa: BLE001 - render safe generic error
        return SmartPredictApiError(
            status_code=None,
            code="unavailable",
            message="This API section is unavailable.",
        )


def _nested_value(
    payload: Any,  # noqa: ANN401
    key: str,
    default: object = "Unavailable",
    *,
    length: object = None,
) -> Any:  # noqa: ANN401
    """Safe nested access for display; no inferred data."""
    if isinstance(payload, SmartPredictApiError) or not isinstance(payload, dict):
        return default
    if key not in payload:
        return default
    value = payload.get(key)
    if length is not None:
        return len(value) if isinstance(value, (list, tuple)) else default
    return value if value is not None else default


def _render_model_summary(model_info: Any) -> None:  # noqa: ANN401
    """Render actual model fields; model version/type if absent is honest."""
    metadata = model_info.get("metadata", {}) if isinstance(model_info, dict) else {}
    model_meta = metadata.get("model", {}) if isinstance(metadata, dict) else {}
    final_test = metadata.get("final_test", {}) if isinstance(metadata, dict) else {}
    metrics = final_test.get("metrics", {}) if isinstance(final_test, dict) else {}

    model_name = (
        model_info.get("selected_model") if isinstance(model_info, dict) else None
    )
    model_version = model_meta.get("version") if isinstance(model_meta, dict) else None
    model_type = model_meta.get("model_type") if isinstance(model_meta, dict) else None
    trained_at = metadata.get("trained_at") if isinstance(metadata, dict) else None

    cols = st.columns(5)
    cols[0].metric("Model", unavailable(model_name))
    cols[1].metric("Model version", unavailable(model_version))
    cols[2].metric("Model type", unavailable(model_type))
    cols[3].metric(
        "Decision threshold",
        format_threshold(
            model_info.get("decision_threshold")
            if isinstance(model_info, dict)
            else None
        ),
    )
    cols[4].metric(
        "Feature count",
        unavailable(
            model_info.get("feature_count") if isinstance(model_info, dict) else None
        ),
    )
    st.caption("Training timestamp: " + unavailable(trained_at))

    st.markdown("**Final-test metrics returned by the API**")
    render_evaluation_metrics(metrics if isinstance(metrics, dict) else {})


main()
