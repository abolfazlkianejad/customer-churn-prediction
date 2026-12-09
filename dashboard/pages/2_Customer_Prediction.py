"""Single-customer prediction page driven entirely by GET /schema."""

from __future__ import annotations

import streamlit as st
from dashboard.api_client import SmartPredictApiError
from dashboard.app import get_api_client, render_configuration_error
from dashboard.components.forms import render_customer_form
from dashboard.components.metrics import render_api_error, render_prediction
from dashboard.config import MissingConfigurationError
from dashboard.data import cached_schema
from dashboard.logic import validate_record


def main() -> None:
    """Render schema-driven form and call FastAPI on submit; no cached prediction."""
    st.title("Customer Prediction")
    st.caption(
        "Dynamic fields from GET /api/v1/schema. "
        "Prediction is performed only by FastAPI."
    )
    st.write(
        "Enter one raw customer record. Required fields are marked `*`. "
        "The optional `Churn` target is not requested. Client checks are a pre-check; "
        "FastAPI revalidates and applies the locked decision threshold."
    )

    try:
        client = get_api_client()
    except MissingConfigurationError as error:
        render_configuration_error(error)
        return

    try:
        schema = cached_schema(client)
    except SmartPredictApiError as error:
        render_api_error(error)
        return

    with st.form("customer_prediction_form", clear_on_submit=False):
        record = render_customer_form(schema, key_prefix="customer")
        submitted = st.form_submit_button("Get prediction", type="primary")

    if not submitted:
        st.info("Complete the required fields and submit. No prediction has been made.")
        return

    issues = validate_record(record, schema)
    if issues:
        st.error("Please correct the following fields. No prediction request was sent.")
        for issue in issues:
            st.write(f"- {issue}")
        return

    try:
        with st.spinner("Scoring one customer with FastAPI…"):
            prediction = client.predict(record)
    except SmartPredictApiError as error:
        render_api_error(error)
        st.caption("No prediction was produced for this submission.")
        return

    render_prediction(prediction)
    st.caption(
        "Source endpoint: POST /api/v1/predict · schema version: "
        f"{schema.get('schema_version', 'Unavailable')} · classification uses "
        "backend `labels`, probability uses `probabilities`, threshold uses "
        "`threshold`."
    )


main()
