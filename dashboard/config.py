"""Server-side configuration for the Streamlit dashboard.

Secrets are read by the Streamlit server, never rendered or passed to browser
JavaScript. Environment variables are supported for containers; Streamlit
secrets are supported for local ``.streamlit/secrets.toml``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

import streamlit as st

from dashboard.api_client import ApiClientConfig, SmartPredictApiClient

_DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
_DEFAULT_API_PREFIX = "/api/v1"
_DEFAULT_API_KEY_HEADER = "X-API-Key"
_DEFAULT_CONNECT_TIMEOUT = 5.0
_DEFAULT_READ_TIMEOUT = 30.0


class MissingConfigurationError(RuntimeError):
    """Dashboard configuration is incomplete or invalid."""


def _secret(
    secrets: Mapping[str, object] | None,
    name: str,
) -> object | None:
    """Read a server-side secret without exposing its value."""
    if secrets is None:
        return None
    try:
        return secrets.get(name)
    except Exception:  # noqa: BLE001 - Streamlit secrets backends vary
        return None


def _streamlit_secrets() -> Mapping[str, object]:
    """Return Streamlit secrets mapping, or an empty mapping when unavailable."""
    try:
        return _StreamlitSecretsAdapter(st.secrets)
    except Exception:  # noqa: BLE001 - missing secrets file should not leak
        return {}


class _StreamlitSecretsAdapter(Mapping[str, object]):
    """Minimal read-only adapter around ``st.secrets``."""

    def __init__(self, secrets: object) -> None:
        self._secrets = secrets

    def __getitem__(self, key: str) -> object:
        return self._secrets[key]  # type: ignore[index]

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


def _config_value(
    secrets: Mapping[str, object],
    environ: Mapping[str, str],
    name: str,
) -> str | None:
    """Read a value from server-side secrets, then environment, never UI."""
    value = _secret(secrets, name)
    if value is None:
        value = environ.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        return str(value)
    return value


def _positive_float(value: str | None, name: str, default: float) -> float:
    """Parse a positive finite timeout."""
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise MissingConfigurationError(f"{name} must be a number.") from exc
    if not parsed > 0 or parsed == float("inf"):
        raise MissingConfigurationError(f"{name} must be a positive finite number.")
    return parsed


def load_api_config(
    *,
    secrets: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
    require_api_key: bool = True,
) -> ApiClientConfig:
    """Load API configuration from Streamlit secrets and/or environment.

    The default is secure: ``SMARTPREDICT_API_KEY`` must be present. The key is
    not accepted from a URL, page input, or prediction record. No value is
    logged. ``require_api_key`` can be false only for isolated unit tests; the
    dashboard runtime uses the secure default.
    """
    env = os.environ if environ is None else environ
    sec = _streamlit_secrets() if secrets is None else secrets

    base_url = _config_value(sec, env, "SMARTPREDICT_API_BASE_URL")
    api_key = _config_value(sec, env, "SMARTPREDICT_API_KEY")
    api_key_header = _config_value(sec, env, "SMARTPREDICT_API_KEY_HEADER")
    connect_timeout = _config_value(sec, env, "SMARTPREDICT_CONNECT_TIMEOUT")
    read_timeout = _config_value(sec, env, "SMARTPREDICT_READ_TIMEOUT")

    if base_url is None or base_url.strip() == "":
        base_url = _DEFAULT_API_BASE_URL
    if require_api_key and (api_key is None or api_key.strip() == ""):
        raise MissingConfigurationError(
            "SMARTPREDICT_API_KEY is required in server-side Streamlit secrets "
            "or the environment. It is not accepted in page inputs or URLs."
        )
    if not api_key_header or api_key_header.strip() == "":
        api_key_header = _DEFAULT_API_KEY_HEADER
    if api_key_header.strip() != api_key_header:
        raise MissingConfigurationError(
            "SMARTPREDICT_API_KEY_HEADER must not have surrounding whitespace."
        )

    return ApiClientConfig(
        base_url=base_url.strip(),
        api_key=api_key or "",
        api_key_header=api_key_header.strip(),
        connect_timeout=_positive_float(
            connect_timeout,
            "SMARTPREDICT_CONNECT_TIMEOUT",
            _DEFAULT_CONNECT_TIMEOUT,
        ),
        read_timeout=_positive_float(
            read_timeout,
            "SMARTPREDICT_READ_TIMEOUT",
            _DEFAULT_READ_TIMEOUT,
        ),
    )


def load_api_prefix(
    *,
    secrets: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Load the API route prefix from server-side configuration."""
    env = os.environ if environ is None else environ
    sec = _streamlit_secrets() if secrets is None else secrets
    prefix = _config_value(sec, env, "SMARTPREDICT_API_PREFIX")
    if prefix is None or prefix.strip() == "":
        return _DEFAULT_API_PREFIX
    normalized = prefix.strip()
    if not normalized.startswith("/"):
        normalized = f"/{normalized}"
    return normalized.rstrip("/") or "/"


def make_api_client() -> SmartPredictApiClient:
    """Build a reusable API client using server-side secrets only."""
    return SmartPredictApiClient(
        load_api_config(),
        api_prefix=load_api_prefix(),
        verify_tls=True,
    )
