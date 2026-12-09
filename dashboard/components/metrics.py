"""Reusable metric cards and prediction rendering."""

from __future__ import annotations

import streamlit as st

from dashboard.api_client import PredictionResponse, SmartPredictApiError
from dashboard.formatting import model_label, unavailable


def render_api_error(error: SmartPredictApiError) -> None:
    """Render a sanitized API error without secrets or raw server details."""
    st.error(f"{error.message}")
    details = []
    if error.status_code is not None:
        details.append(f"HTTP {error.status_code}")
    if error.code:
        details.append(f"code `{error.code}`")
    if details:
        st.caption(" · ".join(details))
    if error.code in {"unauthorized", "forbidden"}:
        st.info(
            "Check server-side SMARTPREDICT_API_KEY, SMARTPREDICT_API_KEY_HEADER, "
            "and SMARTPREDICT_API_BASE_URL. Do not enter secrets in the page."
        )
    elif error.status_code == 413:
        st.info("Reduce chunk size; the backend rejected an oversized request.")
    elif error.status_code == 422:
        st.info("The request did not match the backend schema; no prediction was made.")


def render_prediction(prediction: PredictionResponse) -> None:
    """Display backend output without recomputing classification or threshold."""
    labels = prediction.get("labels", [])
    probabilities = prediction.get("probabilities")
    customer_ids = prediction.get("customer_ids", [])
    threshold = prediction.get("threshold")
    n_records = prediction.get("n_records", len(labels))

    label = int(labels[0]) if labels else None
    probability = probabilities[0] if probabilities else None
    customer_id = customer_ids[0] if customer_ids else None

    if label == 1:
        st.success("## Churn")
    elif label == 0:
        st.success("## No Churn")
    else:
        st.error("No prediction was returned.")
        return

    left, middle, right = st.columns(3)
    left.metric("Decision", f"{model_label(label)} (labels[0]={label})")
    middle.metric(
        "Positive-class churn probability",
        unavailable(probability),
        help=(
            "Positive-class probability returned by FastAPI; "
            "probability is not re-thresholded here."
        ),
    )
    right.metric("Decision threshold", unavailable(threshold))

    st.caption(
        f"labels[0]={label!r}; probabilities[0]={probability!r}; "
        f"threshold={threshold!r}. "
        "Backend values are not recalculated or re-thresholded."
    )
    if probability is None:
        st.warning(
            "Churn probability is unavailable; "
            "classification is still backend `labels[0]`."
        )
    meta_left, meta_right = st.columns(2)
    meta_left.metric("Records scored", n_records)
    meta_right.metric(
        "Customer ID", unavailable(None if customer_id is None else str(customer_id))
    )
