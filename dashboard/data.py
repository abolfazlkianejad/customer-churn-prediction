"""Read-only Streamlit caching. Predictions and customer data are never cached."""

from __future__ import annotations

import streamlit as st

from dashboard.api_client import (
    HealthResponse,
    LimitsResponse,
    ModelInfoResponse,
    SchemaResponse,
    SmartPredictApiClient,
    StatusResponse,
)

_CACHE_TTL_SECONDS = 60


@st.cache_data(ttl=_CACHE_TTL_SECONDS, show_spinner=False)
def cached_health(_client: SmartPredictApiClient) -> HealthResponse:
    """Cache only read-only readiness information."""
    return _client.get_health()


@st.cache_data(ttl=_CACHE_TTL_SECONDS, show_spinner=False)
def cached_status(_client: SmartPredictApiClient) -> StatusResponse:
    """Cache only read-only service status."""
    return _client.get_status()


@st.cache_data(ttl=_CACHE_TTL_SECONDS, show_spinner=False)
def cached_schema(_client: SmartPredictApiClient) -> SchemaResponse:
    """Cache only read-only inference schema."""
    return _client.get_schema()


@st.cache_data(ttl=_CACHE_TTL_SECONDS, show_spinner=False)
def cached_limits(_client: SmartPredictApiClient) -> LimitsResponse:
    """Cache only read-only operational limits."""
    return _client.get_limits()


@st.cache_data(ttl=_CACHE_TTL_SECONDS, show_spinner=False)
def cached_model_info(_client: SmartPredictApiClient) -> ModelInfoResponse:
    """Cache only read-only model information."""
    return _client.get_model_info()
