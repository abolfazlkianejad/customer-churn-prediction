"""ASGI request guards for authentication and true body-size enforcement."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_PUBLIC_LIVENESS_PATH = "/health/live"
_REQUEST_TOO_LARGE_DETAIL = {
    "code": "request_too_large",
    "message": "Request body exceeds the configured limit.",
}


class RequestTooLarge(HTTPException):
    """Raised when actual received bytes exceed the configured limit."""

    def __init__(self) -> None:
        """Build the standard 413 payload."""
        super().__init__(status_code=413, detail=_REQUEST_TOO_LARGE_DETAIL)


class RequestGuardsMiddleware:
    """Authenticate requests and count actual body bytes, including chunks."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        api_key: str | None,
        api_key_header: str,
        allow_unauthenticated: bool,
        max_request_bytes: int,
    ) -> None:
        """Configure the guards for one application instance."""
        self.app = app
        self.api_key = api_key
        self.api_key_header = api_key_header.lower().encode("latin-1")
        self.allow_unauthenticated = allow_unauthenticated
        self.max_request_bytes = max_request_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Apply guards to HTTP requests and delegate all other ASGI scopes."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if not self._authenticated(scope):
            await self._deny(
                401,
                {"code": "unauthorized", "message": "Missing or invalid API key."},
                scope,
                receive,
                send,
            )
            return
        declared = self._declared_length(scope)
        if declared is None and self._has_invalid_content_length(scope):
            await self._deny(
                400,
                {"code": "invalid_request", "message": "Invalid Content-Length."},
                scope,
                receive,
                send,
            )
            return
        if declared is not None and declared > self.max_request_bytes:
            await self._deny(413, _REQUEST_TOO_LARGE_DETAIL, scope, receive, send)
            return

        received = 0

        async def counting_receive() -> Message:
            """Pass each ASGI message through while counting real body bytes."""
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_request_bytes:
                    raise RequestTooLarge
            return message

        await self.app(scope, counting_receive, send)

    def _authenticated(self, scope: Scope) -> bool:
        """Return whether the request satisfies the configured auth policy."""
        if scope.get("path") == _PUBLIC_LIVENESS_PATH:
            return True
        if not self.api_key:
            return self.allow_unauthenticated
        headers = dict(scope.get("headers", []))
        provided = headers.get(self.api_key_header, b"").decode(
            "latin-1", errors="replace"
        )
        return hmac.compare_digest(provided, self.api_key)

    def _content_length(self, scope: Scope) -> bytes | None:
        """Return the raw Content-Length header when present."""
        return dict(scope.get("headers", [])).get(b"content-length")

    def _has_invalid_content_length(self, scope: Scope) -> bool:
        """Detect a present but non-numeric Content-Length header."""
        raw = self._content_length(scope)
        if raw is None:
            return False
        try:
            value = int(raw)
        except ValueError:
            return True
        return value < 0

    def _declared_length(self, scope: Scope) -> int | None:
        """Parse a valid numeric Content-Length header."""
        raw = self._content_length(scope)
        if raw is None:
            return None
        try:
            value = int(raw)
        except ValueError:
            return None
        return value if value >= 0 else None

    async def _deny(
        self,
        status_code: int,
        payload: dict[str, Any],
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """Write one deterministic JSON error response."""
        response = JSONResponse(status_code=status_code, content={"detail": payload})
        await response(scope, receive, send)
