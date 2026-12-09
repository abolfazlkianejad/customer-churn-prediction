"""Bridge Streamlit CSV rows to the pure atomic batch processor."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dashboard.api_client import SmartPredictApiClient
from dashboard.batch import BatchResult, prepare_records, process_batch


def process_batch_with_client(
    client: SmartPredictApiClient,
    rows: list[Mapping[str, Any]],
    *,
    schema: Mapping[str, Any],
    max_batch_records: int,
    max_request_bytes: int,
    id_column: str | None = None,
) -> BatchResult:
    """Prepare exact inference records and submit sequential atomic chunks."""
    records = prepare_records(rows, schema)
    return process_batch(
        records,
        schema=schema,
        max_batch_records=max_batch_records,
        max_request_bytes=max_request_bytes,
        predict_batch=client.predict_batch,
        id_column=id_column,
    )
