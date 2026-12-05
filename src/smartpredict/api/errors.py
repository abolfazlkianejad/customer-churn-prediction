"""Safe, structured error details for external API consumers."""

from __future__ import annotations

import re
from typing import Any

from smartpredict.core.exceptions import (
    ArtifactError,
    ConfigurationError,
    DataValidationError,
    ExplainabilityError,
    PredictionError,
    PredictionValidationError,
    SmartPredictError,
)

_WINDOWS_PATH = re.compile(r"[A-Za-z]:[\\/][^\s\"']*")
_UNIX_PATH = re.compile(r"(?<![\w])/(?:[^\s\"']+)")
_TRACEBACK_FILE = re.compile(r'(?m)^\s*File\s+".*?"[^\n]*$')
_MAX_MESSAGE_LENGTH = 500

ERROR_CODES: dict[type[SmartPredictError], str] = {
    ArtifactError: "artifact_unavailable",
    DataValidationError: "validation_failed",
    PredictionValidationError: "validation_failed",
    PredictionError: "prediction_failed",
    ConfigurationError: "configuration_invalid",
    ExplainabilityError: "explanation_failed",
}


def sanitize_public_text(text: str, *, fallback: str) -> str:
    """Redact internal locations and stack traces from arbitrary text."""
    cleaned = text.strip() or fallback
    cleaned = _TRACEBACK_FILE.sub("[redacted]", cleaned)
    cleaned = _WINDOWS_PATH.sub("[redacted]", cleaned)
    cleaned = _UNIX_PATH.sub("[redacted]", cleaned)
    if "Traceback (most recent call last)" in cleaned:
        cleaned = cleaned.split("Traceback (most recent call last)", 1)[0].strip()
    return cleaned[:_MAX_MESSAGE_LENGTH]


def sanitize_public_message(exc: Exception, *, fallback: str) -> str:
    """Redact internal locations and stack traces from a domain exception."""
    return sanitize_public_text(str(exc), fallback=fallback)


def error_detail(exc: Exception, *, fallback: str) -> dict[str, Any]:
    """Build a consistent error object with a machine-readable code."""
    code = next(
        (
            ERROR_CODES[error_type]
            for error_type in ERROR_CODES
            if isinstance(exc, error_type)
        ),
        "internal_error",
    )
    return {
        "code": code,
        "message": sanitize_public_message(exc, fallback=fallback),
    }
