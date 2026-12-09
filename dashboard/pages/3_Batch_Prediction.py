"""CSV batch prediction using atomic JSON chunks; backend accepts no CSV upload."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from dashboard.api_client import SmartPredictApiError
from dashboard.app import get_api_client, render_configuration_error
from dashboard.batch import (
    csv_validation,
    missing_csv_columns,
    predictions_to_csv,
    prepare_records,
    read_csv_upload,
    required_csv_columns,
)
from dashboard.components.charts import render_batch_distribution
from dashboard.components.metrics import render_api_error
from dashboard.config import MissingConfigurationError
from dashboard.data import cached_limits, cached_schema
from dashboard.processing import process_batch_with_client


def main() -> None:
    """Upload CSV, validate using schema, chunk safely, preserve row alignment."""
    st.title("Batch Prediction")
    st.caption("CSV → pandas in Streamlit → schema checks → JSON batches → FastAPI")
    st.write(
        "The backend accepts JSON only. Streamlit parses CSV, validates required "
        "columns, and splits records into sequential atomic chunks. Failed chunks "
        "are reported; no fabricated predictions are added."
    )

    try:
        client = get_api_client()
    except MissingConfigurationError as error:
        render_configuration_error(error)
        return

    try:
        schema = cached_schema(client)
        limits = cached_limits(client)
    except SmartPredictApiError as error:
        render_api_error(error)
        return

    required = required_csv_columns(schema)
    id_column = schema.get("id_column", "customerID")
    target_column = schema.get("target_column", "Churn")
    max_batch_records = int(limits.get("max_batch_records", 1))
    max_request_bytes = int(limits.get("max_request_bytes", 1))
    batch_enabled = bool(limits.get("batch_enabled", False))

    with st.expander("CSV requirements", expanded=True):
        st.markdown("**Required columns:** `" + "`, `".join(required) + "`")
        st.markdown(
            f"**Identifier:** `{id_column}` is preserved and sent when required."
        )
        st.markdown(
            f"**Optional target:** `{target_column}` is not required; "
            "it is excluded from inference records."
        )
        st.markdown(
            "Unknown extra columns are ignored by the backend. "
            "Blank values are not silently removed."
        )
        st.caption(
            f"Atomic backend limits: max {max_batch_records} records/request; "
            f"max {max_request_bytes} body bytes."
        )

    upload = st.file_uploader(
        "Upload customer CSV", type=["csv"], accept_multiple_files=False
    )
    if upload is None:
        st.info(
            "Upload a CSV to validate and score. No records are persisted by this page."
        )
        return

    try:
        frame = read_csv_upload(upload)
    except Exception:  # noqa: BLE001 - don't expose parser internals
        st.error("Could not parse the uploaded CSV. Use UTF-8 CSV with a header row.")
        return

    if frame.empty:
        st.warning("The uploaded CSV has no data rows.")
        return

    total_rows = len(frame)
    st.metric("Total uploaded records", total_rows)
    st.dataframe(frame.head(10), use_container_width=True, hide_index=True)

    missing = missing_csv_columns(list(frame.columns), schema)
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        st.stop()

    validation = csv_validation(frame, schema)
    if validation.issues:
        st.warning(
            f"{len(validation.issues)} client-side issue(s) found; "
            "backend would reject invalid chunks."
        )
        with st.expander("Validation issues", expanded=True):
            for issue in validation.issues[:100]:
                st.write(f"- {issue}")
            if len(validation.issues) > 100:
                st.caption(f"... and {len(validation.issues) - 100} more")
        # Stop before inference; backend would reject invalid rows anyway.
        st.stop()

    if not batch_enabled:
        st.error("Batch processing is not enabled by GET /api/v1/limits.")
        return

    records = prepare_records(frame.to_dict(orient="records"), schema)
    # `records` preserves original order and excludes target/unused columns.
    _ = records

    if st.button("Score CSV", type="primary"):
        with st.spinner("Scoring sequential atomic chunks with FastAPI…"):
            result = process_batch_with_client(
                client,
                frame.to_dict(orient="records"),
                schema=schema,
                max_batch_records=max_batch_records,
                max_request_bytes=max_request_bytes,
                id_column=id_column,
            )

        summary_cols = st.columns(5)
        summary_cols[0].metric("Total uploaded records", result.total_records)
        summary_cols[1].metric("Successfully processed", result.successful_records)
        summary_cols[2].metric("Failed records", result.failed_records)
        summary_cols[3].metric("Failed chunks", len(result.failed_chunks))
        summary_cols[4].metric(
            "Churn / No Churn", f"{result.churn_count} / {result.no_churn_count}"
        )

        if result.failed_chunks:
            st.error(
                "Some atomic chunks failed. "
                "Failed records have no fabricated predictions."
            )
            st.dataframe(
                [
                    {
                        "chunk_index": failure.chunk_index,
                        "start_index": failure.start_index,
                        "n_records": failure.n_records,
                        "error_code": failure.error_code,
                        "message": failure.message,
                    }
                    for failure in result.failed_chunks
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success(
                f"All {result.successful_records} records processed "
                "successfully in atomic chunks."
            )

        if result.results:
            output = pd.DataFrame(result.results)
            st.dataframe(output, use_container_width=True, hide_index=True)
            labels = [
                int(row["label"])
                for row in result.results
                if row.get("label") in (0, 1)
            ]
            render_batch_distribution(labels, result.probabilities)
            st.download_button(
                "Download predictions CSV",
                data=predictions_to_csv(result.results).encode("utf-8"),
                file_name="smartpredict_predictions.csv",
                mime="text/csv",
            )
            st.caption(
                "Download contains identifiers and predictions only; "
                "no API keys, server paths, or sensitive metadata."
            )
        else:
            st.warning("No successful predictions; nothing to download.")


main()
