"""Schema-driven customer form rendering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st

from dashboard.api_client import SchemaResponse
from dashboard.logic import (
    allowed_values,
    field_help,
    field_label,
    field_name,
    form_fields,
    numeric_range,
    safe_default,
)


def _key_prefix(prefix: str, name: str) -> str:
    """Build a stable widget key without embedding secrets."""
    return f"{prefix}_{name}"


def render_customer_form(
    schema: SchemaResponse, *, key_prefix: str = "customer"
) -> dict[str, Any]:
    """Render dynamic fields from ``GET /schema`` inside a caller-created form."""
    record: dict[str, Any] = {}
    fields = form_fields(schema)
    if not fields:
        st.warning("No inference fields were returned by /api/v1/schema.")
        return record

    for field in fields:
        name = field_name(field)
        data_type = field.get("data_type", "unknown")
        label = field_label(field)
        help_text = field_help(field)
        key = _key_prefix(key_prefix, name)
        default = safe_default(field)
        allowed = allowed_values(field)

        if data_type == "categorical" or (
            data_type == "numeric" and allowed is not None
        ):
            # `index=None` avoids inventing a default when safe_default is null.
            options = allowed or []
            if isinstance(default, (str, int, float, bool)):
                default_string = str(default)
            else:
                default_string = None
            index = options.index(default_string) if default_string in options else None
            selected_value = st.selectbox(
                label, options=options, index=index, key=key, help=help_text
            )
            record[name] = _numeric_domain_output(field, selected_value)
        elif data_type == "numeric":
            lower, upper = numeric_range(field)
            numeric_default: float | None
            if isinstance(default, (int, float)) and not isinstance(default, bool):
                numeric_default = float(default)
            else:
                numeric_default = None
            number_value = st.number_input(
                label,
                min_value=lower,
                max_value=upper,
                value=numeric_default,
                step=_numeric_step(field, lower, upper),
                key=key,
                help=help_text,
                format="%g",
            )
            record[name] = number_value
        else:
            text_value = st.text_input(
                label,
                value="" if default is None else str(default),
                key=key,
                help=help_text,
                placeholder="required" if field.get("required") else "",
            )
            if name == schema.get("id_column"):
                record[name] = text_value
            else:
                record[name] = text_value.strip()

    return record


def _numeric_step(
    field: Mapping[str, Any], lower: float | None, upper: float | None
) -> float:
    """Use integer steps only where values are integer-like; no fabricated data."""
    name = field_name(field)
    if name == "SeniorCitizen":
        return 1.0
    # Current schema does not expose integer type; conservative float step.
    return (
        0.01
        if (lower is None or lower != int(lower))
        or (upper is not None and upper != int(upper))
        else 1.0
    )


def _numeric_domain_output(
    field: Mapping[str, Any], value: str | None
) -> str | int | float | None:
    """Convert selected numeric domain values; backend still validates."""
    if value is None:
        return None
    if field.get("data_type") != "numeric":
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number
