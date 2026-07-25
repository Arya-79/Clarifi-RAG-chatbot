"""
Tests for app.api.middleware.

Verifies API key authentication and rate limiting behavior,
including bypass of public paths and correct HTTP status codes.
"""

import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.middleware import APIKeyMiddleware, RateLimitMiddleware


def _create_test_app(api_key: str | None = None, rate_limit: int = 60) -> FastAPI:
    """Create a minimal FastAPI app with middleware for testing."""
    test_app = FastAPI()

    test_app.add_middleware(RateLimitMiddleware)
    test_app.add_middleware(APIKeyMiddleware)

    @test_app.get("/api/v1/health")
    async def health():
        return {"status": "ok"}

    @test_app.get("/api/v1/protected")
    async def protected():
        return {"data": "secret"}

    @test_app.get("/docs")
    async def docs():
        return {"docs": True}

    return test_app


class TestAPIKeyMiddleware:

    def test_no_key_configured_allows_all(self):
        """When API_KEY is not set, all requests pass through."""
        os.environ.pop("API_KEY", None)
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app()
        client = TestClient(app)

        resp = client.get("/api/v1/protected")
        assert resp.status_code == 200

    def test_valid_key_allows_request(self):
        """Correct X-API-Key header should pass."""
        os.environ["API_KEY"] = "test-secret-key"
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app(api_key="test-secret-key")
        client = TestClient(app)

        resp = client.get(
            "/api/v1/protected",
            headers={"X-API-Key": "test-secret-key"},
        )
        assert resp.status_code == 200

        os.environ.pop("API_KEY", None)
        get_settings.cache_clear()

    def test_invalid_key_returns_401(self):
        """Wrong API key should return 401."""
        os.environ["API_KEY"] = "correct-key"
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app(api_key="correct-key")
        client = TestClient(app)

        resp = client.get(
            "/api/v1/protected",
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 401
        assert "API key" in resp.json()["detail"]

        os.environ.pop("API_KEY", None)
        get_settings.cache_clear()

    def test_missing_key_returns_401(self):
        """No X-API-Key header should return 401 when key is configured."""
        os.environ["API_KEY"] = "my-key"
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app(api_key="my-key")
        client = TestClient(app)

        resp = client.get("/api/v1/protected")
        assert resp.status_code == 401

        os.environ.pop("API_KEY", None)
        get_settings.cache_clear()

    def test_health_bypasses_auth(self):
        """Health endpoint should not require auth."""
        os.environ["API_KEY"] = "my-key"
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app(api_key="my-key")
        client = TestClient(app)

        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

        os.environ.pop("API_KEY", None)
        get_settings.cache_clear()

    def test_docs_bypasses_auth(self):
        """Swagger docs should not require auth."""
        os.environ["API_KEY"] = "my-key"
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app(api_key="my-key")
        client = TestClient(app)

        resp = client.get("/docs")
        assert resp.status_code == 200

        os.environ.pop("API_KEY", None)
        get_settings.cache_clear()


class TestRateLimitMiddleware:

    def test_requests_within_limit_pass(self):
        """Requests within the rate limit should succeed."""
        os.environ["RATE_LIMIT_RPM"] = "10"
        os.environ.pop("API_KEY", None)
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app()
        client = TestClient(app)

        for _ in range(5):
            resp = client.get("/api/v1/protected")
            assert resp.status_code == 200

        os.environ.pop("RATE_LIMIT_RPM", None)
        get_settings.cache_clear()

    def test_exceeding_limit_returns_429(self):
        """Exceeding rate limit should return 429."""
        os.environ["RATE_LIMIT_RPM"] = "3"
        os.environ.pop("API_KEY", None)
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app()
        client = TestClient(app)

        # First 3 should pass
        for _ in range(3):
            resp = client.get("/api/v1/protected")
            assert resp.status_code == 200

        # 4th should be rate limited
        resp = client.get("/api/v1/protected")
        assert resp.status_code == 429
        assert "Rate limit" in resp.json()["detail"]
        assert "Retry-After" in resp.headers

        os.environ.pop("RATE_LIMIT_RPM", None)
        get_settings.cache_clear()

    def test_rate_limit_headers_present(self):
        """Rate limit headers should be in successful responses."""
        os.environ["RATE_LIMIT_RPM"] = "100"
        os.environ.pop("API_KEY", None)
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app()
        client = TestClient(app)

        resp = client.get("/api/v1/protected")
        assert resp.status_code == 200
        assert "X-RateLimit-Limit" in resp.headers
        assert "X-RateLimit-Remaining" in resp.headers

        os.environ.pop("RATE_LIMIT_RPM", None)
        get_settings.cache_clear()

    def test_health_bypasses_rate_limit(self):
        """Health endpoint should not be rate limited."""
        os.environ["RATE_LIMIT_RPM"] = "1"
        os.environ.pop("API_KEY", None)
        from app.config import get_settings
        get_settings.cache_clear()

        app = _create_test_app()
        client = TestClient(app)

        # Health is public — should always pass
        for _ in range(5):
            resp = client.get("/api/v1/health")
            assert resp.status_code == 200

        os.environ.pop("RATE_LIMIT_RPM", None)
        get_settings.cache_clear()

    def test_cleanup_stale_entries(self):
        """cleanup_stale_entries should remove old client records."""
        os.environ.pop("API_KEY", None)
        from app.config import get_settings
        get_settings.cache_clear()

        middleware = RateLimitMiddleware(MagicMock())
        # Manually add a stale entry
        import time
        middleware._requests["1.2.3.4"] = [time.time() - 300]
        removed = middleware.cleanup_stale_entries(max_age=120.0)
        assert removed == 1
        assert "1.2.3.4" not in middleware._requests

        get_settings.cache_clear()
