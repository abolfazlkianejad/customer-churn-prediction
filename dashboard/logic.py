"""Pure schema-driven form and CSV-row logic.

This is only a client-side completeness/domain pre-check. FastAPI remains the
authority for validation, preprocessing, prediction, and decision thresholds.
No preprocessing, imputation, encoding, scaling, or model inference is done here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

Schema = Mapping[str, Any]
Field = Mapping[str, Any]


def schema_fields(schema: Schema) -> list[Field]:
    """Return raw schema fields in backend order."""
    fields = schema.get("fields", [])
    return [field for field in fields if isinstance(field, Mapping)]


def field_name(field: Field) -> str:
    """Return a field name."""
    return str(field.get("name", ""))


def is_target_field(field: Field, schema: Schema) -> bool:
    """Return whether this field is the optional target, not an inference input."""
    return field.get("data_type") == "target" or field_name(field) == schema.get(
        "target_column"
    )


def should_render_field(field: Field, schema: Schema) -> bool:
    """Render required identifiers and model inputs, never optional target."""
    if is_target_field(field, schema):
        return False
    # Required non-model identifier (customerID) is needed for the request.
    return bool(field.get("model_input")) or bool(field.get("required"))


def form_fields(schema: Schema) -> list[Field]:
    """Return dynamic fields for a customer form."""
    return [
        field for field in schema_fields(schema) if should_render_field(field, schema)
    ]


def field_label(field: Field) -> str:
    """Return a readable label including required status."""
    name = field_name(field)
    return f"{name} *" if field.get("required") else name


def field_help(field: Field) -> str:
    """Return concise type/range/domain guidance without inventing defaults."""
    data_type = str(field.get("data_type", "unknown"))
    help_parts = [f"Type: {data_type}"]
    numeric_range = field.get("numeric_range")
    if isinstance(numeric_range, Mapping):
        lower = numeric_range.get("minimum")
        upper = numeric_range.get("maximum")
        if lower is not None and upper is not None:
            help_parts.append(f"inclusive range {lower}..{upper}")
    allowed = field.get("allowed_values")
    if isinstance(allowed, Sequence) and not isinstance(allowed, str) and allowed:
        help_parts.append("allowed: " + ", ".join(str(v) for v in allowed))
    if field.get("safe_default") is None:
        help_parts.append("no safe default provided")
    else:
        help_parts.append(f"default: {field.get('safe_default')}")
    if not field.get("model_input"):
        help_parts.append("identifier, not a model feature")
    return "; ".join(help_parts)


def safe_default(field: Field) -> str | int | float | bool | None:
    """Return a genuinely configured safe default, or None."""
    value = field.get("safe_default")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def numeric_range(field: Field) -> tuple[float | None, float | None]:
    """Return inclusive numeric bounds when present."""
    value = field.get("numeric_range")
    if not isinstance(value, Mapping):
        return None, None
    lower = value.get("minimum")
    upper = value.get("maximum")
    return (
        float(lower)
        if isinstance(lower, (int, float)) and not isinstance(lower, bool)
        else None,
        float(upper)
        if isinstance(upper, (int, float)) and not isinstance(upper, bool)
        else None,
    )


def allowed_values(field: Field) -> list[str] | None:
    """Return configured categorical values, or None if not specified."""
    value = field.get("allowed_values")
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [str(item) for item in value]
    return None


def is_blank(value: Any) -> bool:  # noqa: ANN401
    """Return whether a value is missing or an empty string."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(math.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def _numeric_value(value: Any) -> float | None:  # noqa: ANN401
    """Parse a number for client-side range checking only."""
    if is_blank(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def validate_field_value(field: Field, value: Any) -> list[str]:  # noqa: ANN401
    """Validate one field for UX; backend revalidates authoritatively."""
    name = field_name(field)
    if field.get("required") and is_blank(value):
        return [f"{name} is required."]
    if is_blank(value):
        return []

    data_type = field.get("data_type")
    if data_type == "numeric":
        parsed = _numeric_value(value)
        if parsed is None:
            return [f"{name} must be a finite number."]
        lower, upper = numeric_range(field)
        if lower is not None and parsed < lower:
            return [f"{name} must be >= {lower}."]
        if upper is not None and parsed > upper:
            return [f"{name} must be <= {upper}."]
        allowed = allowed_values(field)
        if allowed is not None and not _numeric_domain_contains(parsed, allowed):
            return [f"{name} must be one of: {', '.join(allowed)}."]
    if data_type == "categorical":
        allowed = allowed_values(field)
        if allowed is not None and _string_value(value) not in allowed:
            return [f"{name} must be one of: {', '.join(allowed)}."]
    return []


def _numeric_domain_contains(parsed: float, allowed: list[str]) -> bool:
    """Compare numeric allowed values numerically where possible."""
    for item in allowed:
        try:
            if parsed == float(item):
                return True
        except ValueError:
            if str(parsed) == item:
                return True
    return False


def _string_value(value: Any) -> str:  # noqa: ANN401
    """Normalize scalar values for domain comparison, not preprocessing."""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value).strip()


def validate_record(record: Mapping[str, Any], schema: Schema) -> list[str]:
    """Return completeness/domain issues for required raw fields."""
    issues: list[str] = []
    required = schema.get("required_fields", [])
    required_names = [str(name) for name in required if isinstance(name, str)]
    fields = {field_name(field): field for field in schema_fields(schema)}
    for name in required_names:
        if name not in record or is_blank(record.get(name)):
            issues.append(f"{name} is required.")
            continue
        field = fields.get(name)
        if field is not None:
            issues.extend(validate_field_value(field, record.get(name)))
    return issues


def required_columns(schema: Schema) -> list[str]:
    """Return required raw columns from backend schema."""
    return [
        str(name) for name in schema.get("required_fields", []) if isinstance(name, str)
    ]


def missing_required_columns(columns: Sequence[str], schema: Schema) -> list[str]:
    """Return required columns absent from a CSV header."""
    present = {str(column).strip() for column in columns}
    return [name for name in required_columns(schema) if name not in present]
