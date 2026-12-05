"""Environment-driven application settings."""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from smartpredict.core.paths import ARTIFACTS_DIR, CONFIGS_DIR, PROJECT_ROOT


class Environment(StrEnum):
    """Deployment environments supported by the application."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Validated settings for every layer of the system.

    Each field can be overridden by an environment variable prefixed with
    ``SMARTPREDICT_`` (for example ``SMARTPREDICT_LOG_LEVEL=DEBUG``) or by a
    matching entry in a local ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="SMARTPREDICT_",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    environment: Environment = Environment.DEVELOPMENT

    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    log_to_file: bool = False
    log_file: Path = ARTIFACTS_DIR / "smartpredict.log"

    random_seed: int = Field(default=42, ge=0)

    project_root: Path = PROJECT_ROOT
    configs_dir: Path = CONFIGS_DIR
    artifacts_dir: Path = ARTIFACTS_DIR
    models_dir_override: Path | None = Field(
        default=None, validation_alias="SMARTPREDICT_MODELS_DIR"
    )
    reports_dir_override: Path | None = Field(
        default=None, validation_alias="SMARTPREDICT_REPORTS_DIR"
    )

    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_prefix: str = "/api/v1"
    max_request_bytes: int = Field(default=1_000_000, ge=1024)
    max_batch_records: int = Field(default=1000, ge=1)
    api_key: str | None = Field(default=None, repr=False)
    api_key_header: str = "X-API-Key"
    # Secure by default: requests are rejected unless an API key is configured
    # or the operator explicitly opts into unauthenticated access. Production
    # rejects the unauthenticated opt-in outright.
    allow_unauthenticated: bool = False
    healthcheck_url: str | None = None
    healthcheck_timeout_seconds: float = Field(default=3.0, gt=0, le=60)

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Normalize and validate the configured logging level.

        Args:
            value: Raw logging level.

        Returns:
            Uppercase logging level.

        Raises:
            ValueError: If the level is not recognized by :mod:`logging`.

        """
        normalized = value.strip().upper()
        valid = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if normalized not in valid:
            msg = f"Invalid log level {value!r}; expected one of {sorted(valid)}."
            raise ValueError(msg)
        return normalized

    @field_validator("api_prefix")
    @classmethod
    def normalize_api_prefix(cls, value: str) -> str:
        """Normalize the API prefix to a leading slash without a trailing one.

        Args:
            value: Raw URL prefix.

        Returns:
            Normalized URL prefix.

        """
        normalized = value.strip()
        if not normalized.startswith("/"):
            normalized = f"/{normalized}"
        return normalized.rstrip("/") or "/"

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: str | None) -> str | None:
        """Reject keys that cannot be compared safely by ``hmac``."""
        if value is not None and not value.isascii():
            msg = "SMARTPREDICT_API_KEY must contain only ASCII characters."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def validate_production_auth(self) -> Settings:
        """Require an API key whenever the service runs in production."""
        if self.environment is Environment.PRODUCTION:
            if not self.api_key:
                msg = (
                    "SMARTPREDICT_API_KEY is required when "
                    "SMARTPREDICT_ENVIRONMENT=production."
                )
                raise ValueError(msg)
            if self.allow_unauthenticated:
                msg = (
                    "SMARTPREDICT_ALLOW_UNAUTHENTICATED cannot be true in "
                    "production."
                )
                raise ValueError(msg)
        return self

    @property
    def models_dir(self) -> Path:
        """Directory containing versioned model bundles."""
        return self.models_dir_override or self.artifacts_dir / "models"

    def healthcheck_target(self) -> str:
        """Return the URL probed by container health checks.

        Wildcard bind addresses are translated to loopback because the probe
        always runs inside the serving container. An explicit
        ``healthcheck_url`` overrides the derived value.
        """
        if self.healthcheck_url:
            return self.healthcheck_url
        host = "127.0.0.1" if self.api_host in {"0.0.0.0", "::"} else self.api_host
        prefix = "" if self.api_prefix == "/" else self.api_prefix
        port = os.environ.get("PORT") or self.api_port
        return f"http://{host}:{port}{prefix}/health"

    @property
    def plots_dir(self) -> Path:
        """Directory containing evaluation figures."""
        return self.artifacts_dir / "plots"

    @property
    def reports_dir(self) -> Path:
        """Directory containing evaluation reports."""
        return self.reports_dir_override or self.artifacts_dir / "reports"

    @property
    def explainability_dir(self) -> Path:
        """Directory containing SHAP explanation artifacts."""
        return self.artifacts_dir / "explainability"

    @property
    def optimization_dir(self) -> Path:
        """Directory containing Optuna studies and threshold artifacts."""
        return self.artifacts_dir / "optimization"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached settings instance.

    Returns:
        Validated application settings.

    """
    return Settings()
