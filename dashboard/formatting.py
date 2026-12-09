"""Display formatting helpers; never infer missing values."""

from __future__ import annotations

from typing import Any


def unavailable(value: object | None) -> str:
    """Return honest unavailable label for missing fields."""
    return "Unavailable" if value is None or value == "" else str(value)


def format_number(value: object | None, *, digits: int = 4) -> str:
    """Format numeric values appropriately; missing remains unavailable."""
    if value is None or isinstance(value, bool):
        return "Unavailable"
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "Unavailable"
    if number != number or number in {float("inf"), float("-inf")}:
        return "Unavailable"
    if number.is_integer() and digits == 0:
        return f"{int(number):,}"
    return f"{number:,.{digits}f}"


def format_percent(value: object | None, *, digits: int = 1) -> str:
    """Format a 0..1 probability as percentage; missing remains unavailable."""
    if value is None or isinstance(value, bool):
        return "Unavailable"
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "Unavailable"
    if number != number or number in {float("inf"), float("-inf")}:
        return "Unavailable"
    return f"{number * 100:.{digits}f}%"


def format_threshold(value: object | None) -> str:
    """Format the backend-provided decision threshold."""
    return format_number(value, digits=4)


def model_label(label: int) -> str:
    """Map backend binary label to churn wording."""
    return "Churn" if int(label) == 1 else "No Churn"


def safe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """Project only safe, already-public model fields; no paths/secrets."""
    public_top_level = (
        "schema_version",
        "artifact_bundle_schema_version",
        "experiment",
        "model",
        "selection",
        "dataset",
        "data_sizes",
        "features",
        "final_test",
        "decision_threshold",
        "generalization",
        "trained_at",
    )
    projected: dict[str, Any] = {}
    for key in public_top_level:
        if key in metadata:
            projected[key] = metadata[key]
    # Backend sanitizes these; remove sensitive keys again defensively.
    cleaned = _remove_sensitive(projected)
    return cleaned if isinstance(cleaned, dict) else {}


def _remove_sensitive(value: Any) -> Any:  # noqa: ANN401
    """Recursively remove path-like keys and values from display metadata."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, child in value.items():
            normalized = str(key).lower()
            if any(
                part in normalized
                for part in ("path", "dir", "root", "file", "secret", "key")
            ):
                continue
            if isinstance(child, str) and (
                _looks_like_path(child) or normalized == "raw_path"
            ):
                continue
            result[str(key)] = _remove_sensitive(child)
        return result
    if isinstance(value, list):
        return [_remove_sensitive(item) for item in value]
    if isinstance(value, str) and _looks_like_path(value):
        return "[redacted]"
    return value


def _looks_like_path(value: str) -> bool:
    """Return true for obvious filesystem path strings."""
    return (
        value.startswith(("/", "\\", "C:\\", "C:/"))
        or "\\" in value
        or value.startswith("/app/")
    )
