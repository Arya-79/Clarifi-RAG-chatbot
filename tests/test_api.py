"""
API integration tests.

Tests the FastAPI endpoints using TestClient with mocked services.
This verifies request validation, response shapes, error handling,
and the wiring between routes and services — without hitting real
APIs or databases.
"""

import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.schemas import ChatResponse, DocumentInfo, SourceChunk


@pytest.fixture(autouse=True)
def _set_env():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    os.environ.setdefault("LOG_LEVEL", "WARNING")
    yield
    from app.config import get_settings
    get_settings.cache_clear()


@pytest.fixture
def sample_doc_info() -> DocumentInfo:
    return DocumentInfo(
        id="abc123hash",
        filename="test_report.pdf",
        page_count=10,
        chunk_count=25,
        indexed_at=datetime.now(timezone.utc),
        file_size_bytes=50000,
    )


@pytest.fixture
def mock_services(sample_doc_info):
    """Patch all service dependencies with mocks."""
    mock_doc_svc = MagicMock()
    mock_doc_svc.list_documents.return_value = [sample_doc_info]
    mock_doc_svc.get_document.return_value = sample_doc_info
    mock_doc_svc.delete_document.return_value = sample_doc_info
    mock_doc_svc.ingest_document = AsyncMock(
        return_value=(sample_doc_info, [MagicMock()])
    )

    mock_vs_svc = MagicMock()
    mock_vs_svc.index_chunks.return_value = ["id1", "id2"]
    mock_vs_svc.delete_document.return_value = 25
    mock_vs_svc.get_total_chunks.return_value = 100

    mock_chain = MagicMock()
    mock_chain.answer = AsyncMock(
        return_value=(
            ChatResponse(
                answer="The answer is 42.",
                sources=[
                    SourceChunk(page=3, content="Relevant text...", score=0.95)
                ],
                session_id="session-123",
            ),
            "session-123",
        )
    )

    return mock_doc_svc, mock_vs_svc, mock_chain


@pytest.fixture
def client(mock_services):
    """Create a TestClient with mocked dependencies."""
    mock_doc_svc, mock_vs_svc, mock_chain = mock_services

    from app.api.dependencies import (
        get_chain,
        get_document_service,
        get_vs_service,
    )
    from app.main import app

    app.dependency_overrides[get_document_service] = lambda: mock_doc_svc
    app.dependency_overrides[get_vs_service] = lambda: mock_vs_svc
    app.dependency_overrides[get_chain] = lambda: mock_chain

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()


# =========================================================================
# Health
# =========================================================================

class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "llm_provider" in data
        assert "documents_indexed" in data


# =========================================================================
# Documents
# =========================================================================

class TestDocumentEndpoints:

    def test_list_documents(self, client):
        resp = client.get("/api/v1/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert "documents" in data
        assert data["total"] == 1
        assert data["documents"][0]["id"] == "abc123hash"

    def test_get_document(self, client):
        resp = client.get("/api/v1/documents/abc123hash")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "abc123hash"
        assert data["filename"] == "test_report.pdf"

    def test_delete_document(self, client):
        resp = client.delete("/api/v1/documents/abc123hash")
        assert resp.status_code == 200
        data = resp.json()
        assert data["document_id"] == "abc123hash"
        assert "deleted" in data["message"].lower()


# =========================================================================
# Upload
# =========================================================================

class TestUploadEndpoint:

    def test_upload_pdf(self, client, sample_pdf_bytes):
        resp = client.post(
            "/api/v1/upload",
            files={"file": ("report.pdf", sample_pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert "document" in data
        assert data["document"]["filename"] == "test_report.pdf"

    def test_upload_rejects_non_pdf_content_type(self, client):
        resp = client.post(
            "/api/v1/upload",
            files={"file": ("image.png", b"fake", "image/png")},
        )
        assert resp.status_code == 400

    def test_upload_missing_file(self, client):
        resp = client.post("/api/v1/upload")
        assert resp.status_code == 422  # FastAPI validation error


# =========================================================================
# Chat
# =========================================================================

class TestChatEndpoint:

    def test_chat_basic(self, client):
        resp = client.post(
            "/api/v1/chat",
            json={"question": "What is the main finding?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data
        assert data["answer"] == "The answer is 42."

    def test_chat_with_session_id(self, client):
        resp = client.post(
            "/api/v1/chat",
            json={
                "question": "Tell me more",
                "session_id": "session-123",
            },
        )
        assert resp.status_code == 200

    def test_chat_with_document_filter(self, client):
        resp = client.post(
            "/api/v1/chat",
            json={
                "question": "What does chapter 1 say?",
                "document_id": "abc123hash",
            },
        )
        assert resp.status_code == 200

    def test_chat_empty_question_rejected(self, client):
        resp = client.post(
            "/api/v1/chat",
            json={"question": ""},
        )
        assert resp.status_code == 422

    def test_chat_missing_question_rejected(self, client):
        resp = client.post("/api/v1/chat", json={})
        assert resp.status_code == 422


# =========================================================================
# Root redirect
# =========================================================================

class TestRoot:

    def test_root_serves_ui_or_redirects(self, client):
        resp = client.get("/", follow_redirects=False)
        if resp.status_code == 200:
            # A built UI (React dist or legacy static) is served.
            assert "text/html" in resp.headers.get("content-type", "")
        else:
            # No UI built in this environment: fall back to API docs.
            assert resp.status_code == 307
            assert "/docs" in resp.headers.get("location", "")
