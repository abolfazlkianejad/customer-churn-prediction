"""Schema-driven form, CSV, atomic chunking, output, and redaction tests."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from dashboard.api_client import PredictionResponse, SchemaResponse
from dashboard.batch import (
    csv_validation,
    inference_record,
    make_chunks,
    missing_csv_columns,
    predictions_to_csv,
    process_batch,
    read_csv_upload,
    required_csv_columns,
    serialized_request_size,
)
from dashboard.formatting import safe_metadata
from dashboard.logic import (
    field_help,
    form_fields,
    safe_default,
    should_render_field,
    validate_record,
)

_SCHEMA: dict[str, Any] = {
    "schema_version": "1.0",
    "id_column": "customerID",
    "target_column": "Churn",
    "target_required": False,
    "positive_label": "Yes",
    "negative_label": "No",
    "feature_names": ["tenure", "Contract"],
    "required_fields": ["customerID", "tenure", "Contract"],
    "optional_fields": ["Churn"],
    "extra_fields_ignored": True,
    "fields": [
        {
            "name": "customerID",
            "data_type": "identifier",
            "required": True,
            "model_input": False,
            "safe_default": None,
        },
        {
            "name": "tenure",
            "data_type": "numeric",
            "required": True,
            "model_input": True,
            "numeric_range": {"minimum": 0, "maximum": 72},
            "allowed_values": None,
            "safe_default": None,
        },
        {
            "name": "Contract",
            "data_type": "categorical",
            "required": True,
            "model_input": True,
            "allowed_values": ["Month-to-month", "One year", "Two year"],
            "safe_default": None,
        },
        {
            "name": "Churn",
            "data_type": "target",
            "required": False,
            "model_input": False,
            "allowed_values": ["Yes", "No"],
            "safe_default": None,
        },
    ],
}


def _record(
    customer_id: str = "C-1", tenure: int = 3, contract: str = "One year"
) -> dict[str, Any]:
    return {"customerID": customer_id, "tenure": tenure, "Contract": contract}


def test_schema_driven_form_logic() -> None:
    """Form uses schema; target not rendered; no invented safe defaults."""
    names = [field["name"] for field in form_fields(_SCHEMA)]
    assert names == ["customerID", "tenure", "Contract"]
    assert "Churn" not in names
    target = _SCHEMA["fields"][3]
    assert should_render_field(target, _SCHEMA) is False
    assert safe_default(_SCHEMA["fields"][1]) is None
    assert "no safe default" in field_help(_SCHEMA["fields"][1])
    assert "identifier" in field_help(_SCHEMA["fields"][0])


def test_customer_identifier_is_not_trimmed_in_single_prediction(
    monkeypatch: Any,
) -> None:
    """Customer identifiers are preserved exactly; validation does not normalize."""
    import dashboard.components.forms as forms_module

    schema: SchemaResponse = {
        "id_column": "customerID",
        "target_column": "Churn",
        "fields": [
            {
                "name": "customerID",
                "data_type": "identifier",
                "required": True,
                "model_input": False,
                "safe_default": None,
            }
        ],
    }
    monkeypatch.setattr(forms_module.st, "text_input", lambda *args, **kwargs: " C-1 ")
    monkeypatch.setattr(forms_module.st, "warning", lambda *args, **kwargs: None)

    record = forms_module.render_customer_form(schema)

    assert record["customerID"] == " C-1 "


def test_required_form_validation() -> None:
    """Required fields and target optionality match backend contract."""
    assert validate_record({}, _SCHEMA)
    assert not validate_record(_record(), _SCHEMA)
    assert not validate_record({**_record(), "Churn": "Yes"}, _SCHEMA)


def test_numeric_range_validation() -> None:
    """Numeric range validation is UX only; backend still revalidates."""
    assert any(
        ">= 0" in issue for issue in validate_record(_record(tenure=-1), _SCHEMA)
    )
    assert any(
        "<= 72" in issue for issue in validate_record(_record(tenure=73), _SCHEMA)
    )
    assert not validate_record(_record(tenure=72), _SCHEMA)
    assert not any(
        "finite number" in issue
        for issue in validate_record(_record(tenure=999999), _SCHEMA)
    )


def test_categorical_value_validation() -> None:
    """Categorical allowed-value validation uses actual schema domains."""
    assert any(
        "Contract" in issue
        for issue in validate_record(_record(contract="Bad"), _SCHEMA)
    )
    assert not validate_record(_record(contract="Two year"), _SCHEMA)


def test_inference_record_excludes_target_and_unused_extra_columns() -> None:
    """Exact API raw record; optional Churn not sent; extras not sent."""
    row = {**_record(), "Churn": "Yes", "unused": "x", "MonthlyCharges": "100"}
    record = inference_record(row, _SCHEMA)
    assert record == _record()
    assert "Churn" not in record
    assert "unused" not in record
    assert "MonthlyCharges" not in record


def test_csv_parsing_and_required_columns() -> None:
    """CSV parsed as strings; blanks not silently removed; required checked."""
    csv_text = "customerID,tenure,Contract\nC-1,3,One year\nC-2,,Two year\n"
    upload = io.BytesIO(csv_text.encode("utf-8"))
    upload.name = "customers.csv"
    frame = read_csv_upload(upload)
    assert list(frame.columns) == ["customerID", "tenure", "Contract"]
    assert frame.loc[1, "tenure"] == ""
    assert len(frame) == 2

    assert missing_csv_columns(["customerID"], _SCHEMA) == ["tenure", "Contract"]
    assert required_csv_columns(_SCHEMA) == ["customerID", "tenure", "Contract"]
    validation = csv_validation(frame, _SCHEMA)
    assert validation.n_rows == 2
    assert not validation.missing_columns
    assert any("tenure is required" in issue for issue in validation.issues)


def test_csv_required_header_validation() -> None:
    """Missing required header reported; no row dropping."""
    frame = pd.DataFrame({"customerID": ["C-1"], "tenure": ["3"]})
    result = csv_validation(frame, _SCHEMA)
    assert result.missing_columns == ["Contract"]
    assert result.n_rows == 1


def test_csv_duplicate_header_rejected() -> None:
    """Pandas cannot silently rename duplicate CSV columns."""
    upload = io.BytesIO(b"customerID,tenure,Contract,customerID\nC-1,3,One year,C-2\n")
    upload.name = "duplicate.csv"
    try:
        read_csv_upload(upload)
    except ValueError as exc:
        assert "duplicate columns" in str(exc)
    else:
        raise AssertionError("duplicate CSV header should be rejected")


def test_csv_duplicate_identifiers_rejected_across_chunks() -> None:
    """Duplicate IDs are checked globally before chunking."""
    records = [
        _record("C-1", tenure=0),
        _record("C-2", tenure=1),
        _record("C-1", tenure=2),
    ]
    called = False

    def predict_batch(_: list[dict[str, Any]]) -> PredictionResponse:
        nonlocal called
        called = True
        raise AssertionError("must not be called")

    result = process_batch(
        records,
        schema=_SCHEMA,
        max_batch_records=1,
        max_request_bytes=10_000_000,
        predict_batch=predict_batch,
    )
    assert result.successful_records == 0
    assert result.failed_records == 3
    assert result.failed_chunks[0].error_code == "duplicate_identifier"
    assert called is False


def test_batch_chunking_by_record_count() -> None:
    """Sequential chunks preserve order and max_batch_records."""
    records = [_record(f"C-{i}", tenure=i) for i in range(5)]
    chunks = make_chunks(records, max_batch_records=2, max_request_bytes=10_000_000)
    assert [len(c.records) for c in chunks] == [2, 2, 1]
    assert [r["customerID"] for c in chunks for r in c.records] == [
        r["customerID"] for r in records
    ]
    assert [c.start_index for c in chunks] == [0, 2, 4]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_batch_chunking_by_serialized_request_size() -> None:
    """Chunks calculate actual compact JSON body size and split safely."""
    records = [_record(f"C-{i}") for i in range(5)]
    one_size = serialized_request_size([records[0]])
    chunks = make_chunks(
        records, max_batch_records=100, max_request_bytes=one_size * 2 + 1
    )
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.records) <= 100
        assert chunk.serialized_request_size <= one_size * 2 + 1
        assert chunk.serialized_request_size == serialized_request_size(chunk.records)
    assert [r["customerID"] for c in chunks for r in c.records] == [
        r["customerID"] for r in records
    ]


def test_batch_rejects_single_oversized_record() -> None:
    """A record that cannot fit is not truncated or sent for uncertain 413."""
    try:
        make_chunks([_record("x" * 5000)], max_batch_records=1, max_request_bytes=100)
    except ValueError as exc:
        assert "exceeds max_request_bytes" in str(exc)
    else:
        raise AssertionError("oversized record should be rejected")


def test_failed_chunk_rolls_back_rows_from_malformed_response() -> None:
    """A failed chunk contributes no rows, including rows appended before failure."""
    records = [_record("C-0"), _record("C-1")]
    malformed_response = {
        "labels": [0, "not-an-integer"],
        "probabilities": [0.1, 0.2],
        "feature_names": [],
        "customer_ids": ["C-0", "C-1"],
        "n_records": 2,
        "threshold": 0.46,
    }

    def predict_batch(_: list[dict[str, Any]]) -> PredictionResponse:
        return malformed_response  # type: ignore[return-value]

    result = process_batch(
        records,
        schema=_SCHEMA,
        max_batch_records=100,
        max_request_bytes=10_000_000,
        predict_batch=predict_batch,
    )

    assert result.results == []
    assert result.successful_records == 0
    assert result.failed_records == 2
    assert len(result.failed_chunks) == 1


def test_failed_chunk_handling_and_row_alignment() -> None:
    """Atomic failed chunk has no fabricated predictions; success aligned."""
    records = [_record(f"C-{i}") for i in range(4)]

    def predict_batch(chunk: list[dict[str, Any]]) -> PredictionResponse:
        if chunk[0]["customerID"] == "C-2":
            raise RuntimeError("backend failed")
        return {
            "labels": [1] * len(chunk),
            "probabilities": [0.9] * len(chunk),
            "feature_names": ["f"],
            "customer_ids": [r["customerID"] for r in chunk],
            "n_records": len(chunk),
            "threshold": 0.46,
        }

    result = process_batch(
        records,
        schema=_SCHEMA,
        max_batch_records=2,
        max_request_bytes=10_000_000,
        predict_batch=predict_batch,
    )
    assert result.total_records == 4
    assert result.successful_records == 2
    assert result.failed_records == 2
    assert len(result.failed_chunks) == 1
    assert result.failed_chunks[0].start_index == 2
    assert [r["input_index"] for r in result.results] == [0, 1]
    assert [r["customer_id"] for r in result.results] == ["C-0", "C-1"]
    failed_ids = {r["customer_id"] for r in result.results}
    assert "C-2" not in failed_ids
    assert "C-3" not in failed_ids


def test_result_to_input_row_alignment_and_original_identifiers() -> None:
    """Output preserves original order and customerID."""
    records = [_record(f"C-{i}", tenure=i) for i in range(3)]

    def predict_batch(chunk: list[dict[str, Any]]) -> PredictionResponse:
        return {
            "labels": [0] * len(chunk),
            "probabilities": [0.1] * len(chunk),
            "feature_names": [],
            "customer_ids": [r["customerID"] for r in chunk],
            "n_records": len(chunk),
            "threshold": 0.46,
        }

    result = process_batch(
        records,
        schema=_SCHEMA,
        max_batch_records=100,
        max_request_bytes=10_000_000,
        predict_batch=predict_batch,
    )
    assert [r["input_index"] for r in result.results] == [0, 1, 2]
    assert [r["customer_id"] for r in result.results] == ["C-0", "C-1", "C-2"]
    assert result.no_churn_count == 3


def test_prediction_csv_preserves_numeric_values() -> None:
    """CSV probability/threshold output is not rendered with binary float noise."""
    csv_output = predictions_to_csv(
        [
            {
                "customer_id": "C-1",
                "input_index": 0,
                "prediction": "Churn",
                "label": 1,
                "churn_probability": 0.1,
                "decision_threshold": 0.46,
            }
        ]
    )

    assert ",0.1,0.46" in csv_output


def test_csv_output_generation_and_no_secrets() -> None:
    """Download has identifiers/predictions only; CSV injection is escaped."""
    csv_output = predictions_to_csv(
        [
            {
                "customer_id": "=cmd",
                "input_index": 0,
                "prediction": "Churn",
                "label": 1,
                "churn_probability": 0.9,
                "decision_threshold": 0.46,
                "api_key": "secret",
                "server_path": "/app/artifacts",
            }
        ]
    )
    assert "customer_id" in csv_output
    assert not any(line.startswith("=cmd") for line in csv_output.splitlines())
    assert "'=cmd," in csv_output
    assert "secret" not in csv_output
    assert "/app/artifacts" not in csv_output
    assert "api_key" not in csv_output


def test_prediction_rendering_uses_exact_backend_values(
    monkeypatch: Any,
) -> None:
    """Labels, probability, threshold, and raw values are not rounded/recalculated."""
    import dashboard.components.metrics as metrics_module

    captured: list[tuple[str, object]] = []

    class Column:
        def metric(
            self, label: str, value: object, help: str | None = None
        ) -> None:
            captured.append((label, value))

    def columns(count: int) -> list[Column]:
        return [Column() for _ in range(count)]

    monkeypatch.setattr(metrics_module.st, "columns", columns)
    monkeypatch.setattr(metrics_module.st, "success", lambda *args, **kwargs: None)
    monkeypatch.setattr(metrics_module.st, "caption", lambda *args, **kwargs: None)
    monkeypatch.setattr(metrics_module.st, "warning", lambda *args, **kwargs: None)

    metrics_module.render_prediction(
        {
            "labels": [1],
            "probabilities": [0.123456789],
            "feature_names": ["f"],
            "customer_ids": ["C-1"],
            "n_records": 1,
            "threshold": 0.4600000001,
        }
    )

    values = dict(captured)
    assert "labels[0]=1" in values["Decision"]  # type: ignore[operator]
    assert values["Positive-class churn probability"] == "0.123456789"
    assert values["Decision threshold"] == "0.4600000001"


def test_safe_metadata_redaction() -> None:
    """Safe metadata removes paths, secrets, keys, artifacts."""
    cleaned = safe_metadata(
        {
            "model": {"selected": "xgboost", "raw_path": "C:\\secrets\\x"},
            "api_key": "secret",
            "artifact_integrity": {"files": {}},
            "final_test": {"metrics": {"roc_auc": 0.8}},
        }
    )
    assert cleaned["model"] == {"selected": "xgboost"}
    assert "api_key" not in cleaned
    assert "artifact_integrity" not in cleaned
    assert cleaned["final_test"]["metrics"]["roc_auc"] == 0.8


def test_serialized_request_size_matches_incremental_chunk_accounting() -> None:
    """Incremental accounting equals the existing full-serialization function."""
    records = [_record(f"C-{index}", tenure=index) for index in range(7)]
    expected = serialized_request_size(records)

    chunks = make_chunks(
        records,
        max_batch_records=100,
        max_request_bytes=10_000_000,
    )

    assert len(chunks) == 1
    assert chunks[0].serialized_request_size == expected


def test_chunk_byte_limit_boundary_is_exact() -> None:
    """A chunk includes exactly the records whose body fits the byte limit."""
    records = [_record(f"C-{index}", tenure=index) for index in range(4)]
    limit = serialized_request_size(records[:2])

    chunks = make_chunks(records, max_batch_records=100, max_request_bytes=limit)

    assert [len(chunk.records) for chunk in chunks] == [2, 2]
    assert chunks[0].serialized_request_size == limit
    assert chunks[1].serialized_request_size == serialized_request_size(records[2:])

    exact = make_chunks(records[:2], max_batch_records=100, max_request_bytes=limit)
    assert len(exact) == 1
    assert exact[0].serialized_request_size == limit


def test_make_chunks_serializes_each_record_exactly_once(
    monkeypatch: Any,
) -> None:
    """Chunking never re-serializes the growing candidate list."""
    import dashboard.batch as batch_module

    original_dumps = batch_module.json.dumps
    serialized_values: list[Any] = []

    def counting_dumps(*args: Any, **kwargs: Any) -> str:
        serialized_values.append(args[0])
        return original_dumps(*args, **kwargs)

    monkeypatch.setattr(batch_module.json, "dumps", counting_dumps)
    records = [_record(f"C-{index}", tenure=index) for index in range(6)]

    chunks = make_chunks(
        records,
        max_batch_records=2,
        max_request_bytes=10_000_000,
    )

    assert len(chunks) == 3
    assert len(serialized_values) == len(records)
    assert [set(value) for value in serialized_values] == [
        set(record) for record in records
    ]
