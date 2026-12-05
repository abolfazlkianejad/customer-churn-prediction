"""Tests for the dependency-free container health probe."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from smartpredict.cli.serve import build_parser
from smartpredict.config.settings import Settings
from smartpredict.deployment import healthcheck


class _FakeResponse:
    """Minimal urlopen response used by probe tests."""

    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_: Any) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_parser_uses_configured_health_endpoint() -> None:
    """The probe defaults to the configured API prefix."""
    args = healthcheck.build_parser().parse_args([])
    assert args.url.endswith("/api/v1/health")
    assert args.timeout > 0


def test_platform_port_overrides_health_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Container health uses the same platform PORT as Uvicorn."""
    monkeypatch.setenv("PORT", "18100")
    assert build_parser().parse_args([]).port == 18100

    settings = Settings(_env_file=None, api_port=8000)
    assert settings.healthcheck_target() == "http://127.0.0.1:18100/api/v1/health"


def test_probe_accepts_ready_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ready health payload returns success."""
    payload = {
        "status": "ok",
        "artifacts_ready": True,
        "model_loaded": True,
        "preprocessor_loaded": True,
        "model_name": "xgboost",
    }
    monkeypatch.setattr(
        healthcheck, "urlopen", lambda url, timeout=None: _FakeResponse(payload)
    )

    assert healthcheck.probe("http://test/health", timeout=1.0) is True


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "ok", "artifacts_ready": False},
        {"status": "ok"},
        {"status": "degraded", "artifacts_ready": True},
    ],
)
def test_probe_rejects_unready_response(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    """Incomplete or unhealthy payloads return failure."""
    monkeypatch.setattr(
        healthcheck, "urlopen", lambda url, timeout=None: _FakeResponse(payload)
    )

    assert healthcheck.probe("http://test/health", timeout=1.0) is False


def test_probe_handles_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connection failures are converted into a boolean result."""

    def fail(*_: Any, **__: Any) -> None:
        raise OSError("offline")

    monkeypatch.setattr(healthcheck, "urlopen", fail)

    assert healthcheck.probe("http://test/health", timeout=1.0) is False


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/health",
        "file:///etc/passwd",
        "http:///health",
        "https:///health",
        "example.com/health",
        "",
    ],
)
def test_probe_rejects_unsupported_urls_without_network_access(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """Only http(s) URLs with a host are ever opened."""
    called = False

    def forbidden_open(*_: Any, **__: Any) -> None:
        """Fail if an unsupported URL reaches the network layer."""
        nonlocal called
        called = True
        raise AssertionError("urlopen must not be called for invalid URLs")

    monkeypatch.setattr(healthcheck, "urlopen", forbidden_open)

    assert healthcheck.probe(url, timeout=1.0) is False
    assert called is False


def test_probe_sends_api_key_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe authenticates with the configured key without logging it."""
    payload = {"status": "ok", "artifacts_ready": True}
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeResponse:
        captured["headers"] = {
            key.lower(): value for key, value in request.header_items()
        }
        captured["method"] = request.method
        return _FakeResponse(payload)

    monkeypatch.setattr(healthcheck, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        healthcheck,
        "get_settings",
        lambda: SimpleNamespace(api_key="secret", api_key_header="X-API-Key"),
    )

    assert healthcheck.probe("http://test/health", timeout=1.0) is True
    assert captured["headers"]["x-api-key"] == "secret"
    assert captured["method"] == "GET"


def test_probe_uses_configured_header_and_allows_explicit_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Header name and key can come from runtime settings or explicit arguments."""
    payload = {"status": "ok", "artifacts_ready": True}
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeResponse:
        captured["headers"] = {
            key.lower(): value for key, value in request.header_items()
        }
        return _FakeResponse(payload)

    monkeypatch.setattr(healthcheck, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        healthcheck,
        "get_settings",
        lambda: SimpleNamespace(api_key="from-settings", api_key_header="X-Custom-Key"),
    )

    assert (
        healthcheck.probe(
            "http://test/health",
            timeout=1.0,
            api_key="explicit-key",
            api_key_header="X-Other-Key",
        )
        is True
    )
    assert captured["headers"]["x-other-key"] == "explicit-key"
    assert "x-custom-key" not in captured["headers"]


def test_probe_omits_api_key_when_unauthenticated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No key header is sent when no key is configured."""
    payload = {"status": "ok", "artifacts_ready": True}
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float | None = None) -> _FakeResponse:
        captured["headers"] = {
            key.lower(): value for key, value in request.header_items()
        }
        return _FakeResponse(payload)

    monkeypatch.setattr(healthcheck, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        healthcheck,
        "get_settings",
        lambda: SimpleNamespace(api_key=None, api_key_header="X-API-Key"),
    )

    assert healthcheck.probe("http://test/health", timeout=1.0) is True
    assert "x-api-key" not in captured["headers"]


def test_main_returns_process_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command line wrapper maps probe results to 0 and 1."""
    payload = {"status": "ok", "artifacts_ready": True}
    monkeypatch.setattr(
        healthcheck, "urlopen", lambda url, timeout=None: _FakeResponse(payload)
    )

    assert healthcheck.main(["--url", "http://test/health", "--timeout", "1"]) == 0
