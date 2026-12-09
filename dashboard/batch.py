"""Atomic batch chunking, CSV inference records, and result alignment."""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from dashboard.api_client import PredictionResponse
from dashboard.logic import (
    Schema,
    field_name,
    is_target_field,
    missing_required_columns,
    required_columns,
    schema_fields,
    validate_record,
)

PredictBatch = Callable[[list[dict[str, Any]]], PredictionResponse]


@dataclass(frozen=True, slots=True)
class Chunk:
    """One atomic batch request and its original input position."""

    chunk_index: int
    start_index: int
    records: list[dict[str, Any]]
    serialized_request_size: int


@dataclass(frozen=True, slots=True)
class ChunkFailure:
    """One atomic chunk that was not successfully processed."""

    chunk_index: int
    start_index: int
    n_records: int
    error_code: str
    message: str


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Summary and output rows; no failed record is assigned a prediction."""

    total_records: int
    successful_records: int
    failed_records: int
    failed_chunks: list[ChunkFailure]
    results: list[dict[str, Any]]

    @property
    def churn_count(self) -> int:
        """Return number of backend label=1 results."""
        return sum(1 for row in self.results if row.get("label") == 1)

    @property
    def no_churn_count(self) -> int:
        """Return number of backend label=0 results."""
        return sum(1 for row in self.results if row.get("label") == 0)

    @property
    def probabilities(self) -> list[float]:
        """Return available positive-class probabilities for histogram display."""
        return [
            float(row["churn_probability"])
            for row in self.results
            if isinstance(row.get("churn_probability"), (int, float))
        ]


@dataclass(frozen=True, slots=True)
class CsvValidationResult:
    """CSV header and row issues; no rows are silently removed."""

    issues: list[str]
    missing_columns: list[str]
    n_rows: int


def _json_safe(value: Any) -> Any:  # noqa: ANN401
    """Convert pandas/scalars to strict JSON without NaN/Infinity."""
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
    if pd.isna(value):
        return ""
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:  # noqa: BLE001 - best-effort conversion
            return str(value)
    return str(value)


def record_to_json(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a strict JSON object without NaN/Infinity."""
    return {str(key): _json_safe(value) for key, value in record.items()}


_REQUEST_PREFIX = '{"records":['
_REQUEST_SUFFIX = "]}"
_EMPTY_REQUEST = '{"records":[]}'


def _compact_json_bytes(value: Any) -> int:
    """Return exact UTF-8 bytes of one value under the API JSON settings."""
    return len(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _record_json_bytes(record: Mapping[str, Any]) -> int:
    """Serialize one inference record exactly once and return its byte size."""
    return _compact_json_bytes(record_to_json(record))


def _request_size(record_bytes_sum: int, n_records: int) -> int:
    """Derive exact request size from per-record bytes and record count."""
    if n_records == 0:
        return len(_EMPTY_REQUEST.encode("utf-8"))
    return (
        len(_REQUEST_PREFIX.encode("utf-8"))
        + record_bytes_sum
        + (n_records - 1)
        + len(_REQUEST_SUFFIX.encode("utf-8"))
    )


def serialized_request_size(records: Sequence[Mapping[str, Any]]) -> int:
    """Return exact UTF-8 size of compact ``{"records": [...]}`` JSON."""
    sizes = [_record_json_bytes(record) for record in records]
    return _request_size(sum(sizes), len(sizes))


def make_chunks(
    records: list[dict[str, Any]],
    *,
    max_batch_records: int,
    max_request_bytes: int,
) -> list[Chunk]:
    """Split sequentially preserving order, count, and serialized byte limits.

    A single record that cannot fit by itself is rejected; it is not truncated
    or silently sent to produce an uncertain 413 result.
    """
    if max_batch_records < 1:
        raise ValueError("max_batch_records must be at least 1.")
    if max_request_bytes < 1:
        raise ValueError("max_request_bytes must be at least 1.")

    chunks: list[Chunk] = []
    current: list[dict[str, Any]] = []
    current_start = 0
    current_bytes_sum = 0
    current_count = 0

    def flush(
        start: int,
        rows: list[dict[str, Any]],
        size: int | None = None,
    ) -> None:
        if rows:
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    start_index=start,
                    records=list(rows),
                    serialized_request_size=(
                        size if size is not None else serialized_request_size(rows)
                    ),
                )
            )

    for index, record in enumerate(records):
        record_bytes = _record_json_bytes(record)
        if current:
            candidate_count = current_count + 1
            candidate_sum = current_bytes_sum + record_bytes
            candidate_size = _request_size(candidate_sum, candidate_count)
        else:
            candidate_count = 1
            candidate_sum = record_bytes
            candidate_size = _request_size(candidate_sum, 1)

        if current and (
            candidate_count > max_batch_records or candidate_size > max_request_bytes
        ):
            flush(
                current_start,
                current,
                _request_size(current_bytes_sum, current_count),
            )
            current = [record]
            current_start = index
            current_count = 1
            current_bytes_sum = record_bytes
            candidate_size = _request_size(record_bytes, 1)
        elif not current:
            current = [record]
            current_start = index
            current_count = 1
            current_bytes_sum = record_bytes
        else:
            current.append(record)
            current_count = candidate_count
            current_bytes_sum = candidate_sum

        if current_count > max_batch_records:
            flush(
                current_start,
                current,
                _request_size(current_bytes_sum, current_count),
            )
            current = []
            current_count = 0
            current_bytes_sum = 0
            continue
        if candidate_size > max_request_bytes:
            if current_count == 1:
                raise ValueError(
                    f"Record at input index {index} exceeds max_request_bytes "
                    f"({max_request_bytes}); reduce its size."
                )
            previous_count = current_count - 1
            previous_sum = current_bytes_sum - record_bytes
            if previous_count > 0:
                flush(
                    current_start,
                    current[:-1],
                    _request_size(previous_sum, previous_count),
                )
            current = [record]
            current_start = index
            current_count = 1
            current_bytes_sum = record_bytes
            if _request_size(record_bytes, 1) > max_request_bytes:
                raise ValueError(
                    f"Record at input index {index} exceeds max_request_bytes "
                    f"({max_request_bytes}); reduce its size."
                )

    flush(
        current_start,
        current,
        _request_size(current_bytes_sum, current_count) if current else None,
    )
    return chunks


def inference_record(row: Mapping[str, Any], schema: Schema) -> dict[str, Any]:
    """Build exact raw API record; omit optional target and unused extra columns."""
    target = schema.get("target_column")
    id_column = schema.get("id_column")
    model_inputs = {
        field_name(field) for field in schema_fields(schema) if field.get("model_input")
    }
    allowed = set(model_inputs)
    if isinstance(id_column, str):
        allowed.add(id_column)
    record: dict[str, Any] = {}
    for field in schema_fields(schema):
        name = field_name(field)
        if name == target or is_target_field(field, schema):
            continue
        if name not in allowed:
            continue
        value = row.get(name, "")
        record[name] = _json_safe(value)
    return record_to_json(record)


def prepare_records(
    rows: Sequence[Mapping[str, Any]], schema: Schema
) -> list[dict[str, Any]]:
    """Convert CSV/form rows to exact inference records in original order."""
    return [inference_record(row, schema) for row in rows]


def validate_csv_rows(rows: Sequence[Mapping[str, Any]], schema: Schema) -> list[str]:
    """Client-side UX checks; backend still revalidates every chunk."""
    issues: list[str] = []
    for index, row in enumerate(rows):
        record = inference_record(row, schema)
        issues.extend(
            f"row {index + 1}: {issue}" for issue in validate_record(record, schema)
        )
    return issues


def missing_csv_columns(columns: Sequence[str], schema: Schema) -> list[str]:
    """Return required schema columns absent from the CSV header."""
    return missing_required_columns(columns, schema)


def required_csv_columns(schema: Schema) -> list[str]:
    """Return required CSV columns from backend schema."""
    return required_columns(schema)


_MAX_CSV_UPLOAD_BYTES = 25 * 1024 * 1024


def _normalized_header_name(name: object) -> str:
    """Normalize a header only for duplicate checks; preserve actual names."""
    return " ".join(str(name).split())


def read_csv_upload(upload: Any) -> pd.DataFrame:  # noqa: ANN401
    """Read UTF-8 CSV as strings; reject duplicate headers; no silent blanks."""
    size = getattr(upload, "size", None)
    if isinstance(size, int) and size > _MAX_CSV_UPLOAD_BYTES:
        raise ValueError("CSV upload exceeds the 25 MiB size limit.")

    upload.seek(0)
    header_frame = pd.read_csv(
        upload,
        header=None,
        nrows=1,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        on_bad_lines="error",
        encoding="utf-8-sig",
    )
    raw_header = [
        _normalized_header_name(value) for value in header_frame.iloc[0].tolist()
    ]
    if len(set(raw_header)) != len(raw_header):
        raise ValueError("CSV header contains duplicate columns after normalization.")

    upload.seek(0)
    frame = pd.read_csv(
        upload,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        on_bad_lines="error",
        encoding="utf-8-sig",
    )
    return frame


def csv_validation(frame: pd.DataFrame, schema: Schema) -> CsvValidationResult:
    """Return header and row issues without modifying the uploaded frame."""
    missing = missing_csv_columns(list(frame.columns), schema)
    issues: list[str] = []
    id_column = schema.get("id_column")
    if missing:
        issues.append("Missing required columns: " + ", ".join(missing))
    else:
        issues.extend(validate_csv_rows(frame.to_dict(orient="records"), schema))
        if isinstance(id_column, str) and id_column in frame.columns:
            identifiers = frame[id_column].astype("string").str.strip()
            if identifiers.duplicated(keep=False).any():
                issues.append(
                    f"Duplicate customer identifiers in `{id_column}` are rejected."
                )
    return CsvValidationResult(
        issues=issues, missing_columns=missing, n_rows=len(frame)
    )


def _prediction_row(
    *,
    input_index: int,
    original_customer_id: str,
    label: int,
    probability: float | None,
    threshold: float,
) -> dict[str, Any]:
    """One aligned output row; no fabricated fields for failures."""
    return {
        "customer_id": original_customer_id,
        "input_index": input_index,
        "label": label,
        "prediction": "Churn" if label == 1 else "No Churn",
        "churn_probability": probability,
        "decision_threshold": threshold,
    }


def process_batch(
    records: list[dict[str, Any]],
    *,
    schema: Schema,
    max_batch_records: int,
    max_request_bytes: int,
    predict_batch: PredictBatch,
    id_column: str | None = None,
) -> BatchResult:
    """Submit atomic chunks sequentially and preserve input-row alignment."""
    identifier = id_column or schema.get("id_column") or "customerID"
    total = len(records)
    results: list[dict[str, Any]] = []
    failed_chunks: list[ChunkFailure] = []

    identifiers = [str(record.get(identifier, "")).strip() for record in records]
    if len(identifiers) != len(set(identifiers)):
        return BatchResult(
            total_records=total,
            successful_records=0,
            failed_records=total,
            failed_chunks=[
                ChunkFailure(
                    chunk_index=0,
                    start_index=0,
                    n_records=total,
                    error_code="duplicate_identifier",
                    message=(
                        "Duplicate customer identifiers are rejected before chunking."
                    ),
                )
            ],
            results=[],
        )

    try:
        chunks = make_chunks(
            records,
            max_batch_records=max_batch_records,
            max_request_bytes=max_request_bytes,
        )
    except ValueError as exc:
        return BatchResult(
            total_records=total,
            successful_records=0,
            failed_records=total,
            failed_chunks=[
                ChunkFailure(
                    chunk_index=0,
                    start_index=0,
                    n_records=total,
                    error_code="request_too_large",
                    message=str(exc),
                )
            ],
            results=[],
        )

    for chunk in chunks:
        chunk_result_start = len(results)
        try:
            response = predict_batch(list(chunk.records))
            labels = response.get("labels", [])
            probabilities = response.get("probabilities")
            n_records = response.get("n_records")
            if (
                not isinstance(labels, list)
                or len(labels) != len(chunk.records)
                or n_records != len(chunk.records)
            ):
                raise ValueError("Backend response does not match chunk length.")
            if probabilities is not None and len(probabilities) != len(chunk.records):
                raise ValueError(
                    "Backend probability list does not match chunk length."
                )
            threshold = float(response["threshold"])
            for offset, original in enumerate(chunk.records):
                label = int(labels[offset])
                probability: float | None = None
                if probabilities is not None:
                    probability = float(probabilities[offset])
                customer_id = str(original.get(identifier, ""))
                results.append(
                    _prediction_row(
                        input_index=chunk.start_index + offset,
                        original_customer_id=customer_id,
                        label=label,
                        probability=probability,
                        threshold=threshold,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - atomic chunk: report, never fake
            # Roll back any rows appended before a malformed response was detected.
            del results[chunk_result_start:]
            error_code = getattr(exc, "code", "chunk_failed")
            message = str(exc) or "Chunk failed."
            # API errors are already sanitized; do not include secrets/payloads.
            failed_chunks.append(
                ChunkFailure(
                    chunk_index=chunk.chunk_index,
                    start_index=chunk.start_index,
                    n_records=len(chunk.records),
                    error_code=str(error_code),
                    message=message[:500],
                )
            )

    successful = len(results)
    return BatchResult(
        total_records=total,
        successful_records=successful,
        failed_records=total - successful,
        failed_chunks=failed_chunks,
        results=results,
    )


def _csv_cell(value: Any) -> str:  # noqa: ANN401
    """Format a cell and prevent spreadsheet formula injection on download."""
    if value is None:
        return ""
    if isinstance(value, bool):
        text = "1" if value else "0"
    elif isinstance(value, float):
        text = "" if not math.isfinite(value) else str(value)
    else:
        text = str(value)
    if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


def predictions_to_csv(results: Sequence[Mapping[str, Any]]) -> str:
    """Generate safe CSV with identifiers and predictions only; no secrets/paths."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "customer_id",
            "input_index",
            "prediction",
            "churn_label",
            "churn_probability",
            "decision_threshold",
        ]
    )
    for row in results:
        writer.writerow(
            [
                _csv_cell(row.get("customer_id")),
                _csv_cell(row.get("input_index")),
                _csv_cell(row.get("prediction")),
                _csv_cell(row.get("label")),
                _csv_cell(row.get("churn_probability")),
                _csv_cell(row.get("decision_threshold")),
            ]
        )
    return output.getvalue()
