"""
Security middleware for the RAG API.

Provides two middleware components:
1. API Key Authentication — optional bearer/header-based auth
2. Rate Limiting — per-client-IP sliding window rate limiter

Both are configurable via environment variables and can be
disabled independently.
"""

import time
from collections import defaultdict
from threading import Lock

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Paths that bypass authentication and rate limiting
PUBLIC_PATHS = {"/", "/docs", "/redoc", "/openapi.json", "/api/v1/health"}

# Server-Sent Events endpoints. Starlette's BaseHTTPMiddleware wraps the
# response in a way that does not cooperate with a long-lived streaming
# body: touching the response after call_next() causes the connection to
# be closed while the generator is still producing output, which the
# client sees as a truncated transfer. These paths are therefore passed
# straight through without post-processing.
STREAMING_PATHS = ("/api/v1/chat/stream",)


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Optional API key authentication middleware.

    If API_KEY is set in the environment, all non-public endpoints
    require the key in the X-API-Key header. If API_KEY is not set,
    this middleware is a no-op.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        settings = get_settings()

        # Skip if no API key configured
        if not settings.api_key:
            return await call_next(request)

        # Skip public paths
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        # Skip Swagger UI assets
        if request.url.path.startswith("/docs") or request.url.path.startswith("/redoc"):
            return await call_next(request)

        # Check header
        provided_key = request.headers.get("X-API-Key", "")
        if provided_key != settings.api_key:
            logger.warning(
                "auth_failed",
                path=request.url.path,
                client=request.client.host if request.client else "unknown",
            )
            return JSONResponse(
                status_code=401,
                content={
                    "detail": "Invalid or missing API key. "
                    "Provide a valid key in the X-API-Key header.",
                    "error_type": "AuthenticationError",
                },
            )

        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-client-IP sliding window rate limiter.

    Uses an in-memory token bucket approach. Each client IP gets
    RATE_LIMIT_RPM requests per 60-second window. Exceeding the
    limit returns 429 Too Many Requests.

    For production at scale, replace with Redis-based rate limiting.
    """

    def __init__(self, app):
        super().__init__(app)
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    async def dispatch(self, request: Request, call_next) -> Response:
        settings = get_settings()

        # Skip public paths
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        window = 60.0  # 1 minute
        max_requests = settings.rate_limit_rpm

        with self._lock:
            # Clean old entries outside the window
            self._requests[client_ip] = [
                ts for ts in self._requests[client_ip]
                if now - ts < window
            ]

            if len(self._requests[client_ip]) >= max_requests:
                retry_after = int(
                    window - (now - self._requests[client_ip][0])
                )
                logger.warning(
                    "rate_limit_exceeded",
                    client=client_ip,
                    path=request.url.path,
                    requests_in_window=len(self._requests[client_ip]),
                )
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": f"Rate limit exceeded. Max {max_requests} "
                        f"requests per minute. Retry after {retry_after}s.",
                        "error_type": "RateLimitExceeded",
                    },
                    headers={"Retry-After": str(retry_after)},
                )

            self._requests[client_ip].append(now)

        response = await call_next(request)

        # Streaming responses are returned untouched — see STREAMING_PATHS.
        # The quota above was still counted, so rate limiting applies; only
        # the informational headers are skipped.
        if request.url.path.startswith(STREAMING_PATHS):
            return response

        # Add rate limit headers
        remaining = max_requests - len(self._requests.get(client_ip, []))
        response.headers["X-RateLimit-Limit"] = str(max_requests)
        response.headers["X-RateLimit-Remaining"] = str(max(0, remaining))

        return response

    def cleanup_stale_entries(self, max_age: float = 120.0) -> int:
        """Remove entries for clients who haven't made requests recently."""
        now = time.time()
        stale = []
        with self._lock:
            for ip, timestamps in self._requests.items():
                if not timestamps or (now - timestamps[-1]) > max_age:
                    stale.append(ip)
            for ip in stale:
                del self._requests[ip]
        return len(stale)
