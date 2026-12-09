"""Safe model-information page backed only by GET /model/info."""

from __future__ import annotations

import streamlit as st
from dashboard.api_client import SmartPredictApiError
from dashboard.app import get_api_client, render_configuration_error
from dashboard.components.metrics import render_api_error
from dashboard.config import MissingConfigurationError
from dashboard.data import cached_model_info
from dashboard.formatting import format_threshold, safe_metadata, unavailable


def main() -> None:
    """Display actual model metadata; never expose artifacts, paths, or secrets."""
    st.title("Model Information")
    st.caption("Read-only model card from GET /api/v1/model/info. No artifact access.")

    try:
        client = get_api_client()
    except MissingConfigurationError as error:
        render_configuration_error(error)
        return

    try:
        with st.spinner("Loading model information…"):
            info = cached_model_info(client)
    except SmartPredictApiError as error:
        render_api_error(error)
        return

    metadata = info.get("metadata", {})
    model_meta = metadata.get("model", {}) if isinstance(metadata, dict) else {}
    selected = info.get("selected_model")
    model_name = (
        model_meta.get("name", selected) if isinstance(model_meta, dict) else selected
    )
    model_version = model_meta.get("version") if isinstance(model_meta, dict) else None
    model_type = model_meta.get("model_type") if isinstance(model_meta, dict) else None
    feature_names = info.get("feature_names", [])

    cols = st.columns(4)
    cols[0].metric("Model name", unavailable(model_name or selected))
    cols[1].metric("Model version", unavailable(model_version))
    cols[2].metric("Model type", unavailable(model_type))
    cols[3].metric(
        "Decision threshold", format_threshold(info.get("decision_threshold"))
    )

    st.divider()
    left, right = st.columns(2)
    left.metric("Feature count", unavailable(info.get("feature_count")))
    right.metric("Model name from health contract", unavailable(selected))
    st.caption(
        "Feature names are transformed model features returned by the backend, "
        "not raw CSV columns. Raw inference schema is available separately "
        "from GET /api/v1/schema."
    )
    st.dataframe(
        [{"feature": name} for name in feature_names],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Safe public metadata")
    st.json(safe_metadata(metadata if isinstance(metadata, dict) else {}))
    st.caption(
        "Only public metadata returned by FastAPI is shown. Paths, secrets, "
        "artifact integrity, internal artifacts, API keys, and server "
        "configuration are not displayed."
    )


main()
