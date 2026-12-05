"""FastAPI application factory for the SmartPredict inference service."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from smartpredict.api.dependencies import (
    ModelArtifacts,
    _cached_artifacts,
    get_artifacts,
)
from smartpredict.api.errors import error_detail, sanitize_public_text
from smartpredict.api.middleware import RequestGuardsMiddleware
from smartpredict.api.routes import router
from smartpredict.config.settings import Settings, get_settings
from smartpredict.core.exceptions import (
    ArtifactError,
    ConfigurationError,
    DataValidationError,
    ExplainabilityError,
    PredictionValidationError,
    SmartPredictError,
)
from smartpredict.core.logging import get_logger

logger = get_logger(__name__)

_HTTP_STATUS_CODES: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "too_many_requests",
    500: "internal_error",
    503: "service_unavailable",
}


def _error(status_code: int, detail: object) -> JSONResponse:
    """Build the uniform JSON error response."""
    return JSONResponse(status_code=status_code, content={"detail": detail})


def _register_error_handlers(app: FastAPI) -> None:
    """Map project exceptions to deterministic HTTP status codes."""

    def artifact_error(request: Request, exc: Exception) -> JSONResponse:
        """Report missing or unreadable artifacts as unavailable."""
        logger.error(
            "Artifact failure at %s: %s: %s",
            request.url.path,
            type(exc).__name__,
            exc,
        )
        detail = error_detail(exc, fallback="Model artifacts are unavailable.")
        detail["code"] = "artifact_unavailable"
        detail["message"] = "Model artifacts are unavailable."
        return _error(503, detail)

    def bad_request(request: Request, exc: Exception) -> JSONResponse:
        """Report invalid requests with sanitized domain error messages."""
        logger.info(
            "Request rejected at %s: %s: %s",
            request.url.path,
            type(exc).__name__,
            exc,
        )
        return _error(400, error_detail(exc, fallback="Request was rejected."))

    def validation_error(request: Request, exc: Exception) -> JSONResponse:
        """Use the same structured error envelope for schema violations."""
        validation_exc = (
            exc if isinstance(exc, RequestValidationError) else None
        )
        errors = [
            {
                "loc": [str(part) for part in error.get("loc", ())],
                "msg": str(error.get("msg", "Invalid value.")),
                "type": str(error.get("type", "value_error")),
            }
            for error in (validation_exc.errors() if validation_exc else [])
        ]
        logger.info("Request validation failed at %s", request.url.path)
        return _error(
            422,
            {
                "code": "validation_error",
                "message": "Request validation failed.",
                "errors": errors,
            },
        )

    def http_error(request: Request, exc: Exception) -> JSONResponse:
        """Normalize framework HTTP errors without leaking internals."""
        if not isinstance(exc, StarletteHTTPException):
            return server_error(request, exc)
        detail = exc.detail
        if (
            isinstance(detail, dict)
            and "code" in detail
            and "message" in detail
        ):
            payload: dict[str, object] = dict(detail)
        else:
            fallback = (
                "Request failed."
                if exc.status_code >= 400
                else "Request completed."
            )
            payload = {
                "code": _HTTP_STATUS_CODES.get(exc.status_code, "http_error"),
                "message": sanitize_public_text(
                    str(detail) if detail is not None else "", fallback=fallback
                ),
            }
        return _error(exc.status_code, payload)

    def server_error(request: Request, exc: Exception) -> JSONResponse:
        """Report unexpected errors without exposing internals."""
        logger.error(
            "Unhandled application error at %s",
            request.url.path,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return _error(
            500,
            {
                "code": "internal_error",
                "message": "Internal application error.",
            },
        )

    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(ArtifactError, artifact_error)
    for error_type in (
        PredictionValidationError,
        DataValidationError,
        ConfigurationError,
        ExplainabilityError,
    ):
        app.add_exception_handler(error_type, bad_request)
    app.add_exception_handler(SmartPredictError, server_error)
    app.add_exception_handler(Exception, server_error)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API application without loading artifacts at import time."""
    effective = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Warm the saved artifact cache and log lifecycle transitions."""
        logger.info(
            "SmartPredict API starting (environment=%s, prefix=%s)",
            effective.environment.value,
            effective.api_prefix,
        )
        try:
            artifacts = _cached_artifacts(
                str(effective.models_dir),
                str(effective.reports_dir),
                str(effective.configs_dir),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "SmartPredict API startup failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            raise
        app.state.artifacts = artifacts
        logger.info(
            "SmartPredict API ready (model=%s, features=%d, threshold=%s)",
            artifacts.selected_model,
            len(artifacts.feature_names),
            artifacts.threshold,
        )
        try:
            yield
        finally:
            logger.info("SmartPredict API shutdown complete")

    app = FastAPI(
        title="SmartPredict Customer Churn API",
        description=(
            "Inference API backed by saved XGBoost and preprocessing artifacts."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = effective

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        """Return minimal process liveness without touching artifacts or secrets."""
        return {"status": "ok"}

    app.add_middleware(
        RequestGuardsMiddleware,
        api_key=effective.api_key,
        api_key_header=effective.api_key_header,
        allow_unauthenticated=effective.allow_unauthenticated,
        max_request_bytes=effective.max_request_bytes,
    )

    def artifacts_dependency() -> ModelArtifacts:
        """Load artifacts from the settings supplied to this application."""
        return _cached_artifacts(
            str(effective.models_dir),
            str(effective.reports_dir),
            str(effective.configs_dir),
        )

    app.dependency_overrides[get_artifacts] = artifacts_dependency
    app.dependency_overrides[get_settings] = lambda: effective
    prefix = "" if effective.api_prefix == "/" else effective.api_prefix
    app.include_router(router, prefix=prefix)
    _register_error_handlers(app)
    return app
