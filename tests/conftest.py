"""
Shared test fixtures.

Provides reusable components for all test modules:
- Temporary directories for isolated file operations
- A minimal valid PDF byte string for upload testing
- A pre-configured test client with dependency overrides
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def tmp_dir():
    """Create a temporary directory that is cleaned up after the test."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """
    Point every test at a fresh, throwaway SQLite database.

    Without this, tests share the developer's ./data/app.db, so they both
    pollute real data and inherit whatever schema happens to be on disk.
    Each test gets an empty DB built from the current models, guaranteeing
    isolation and that schema changes are always exercised.
    """
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    from app.config import get_settings
    from app.db import session as db_session

    get_settings.cache_clear()
    db_session.dispose_engine()
    db_session.init_db()

    yield

    db_session.dispose_engine()
    get_settings.cache_clear()


def _build_pdf(page_texts: list[str]) -> bytes:
    """
    Assemble a valid single- or multi-page PDF with correct xref offsets.

    Hand-writing xref byte offsets is error-prone (the previous fixture had a
    broken xref, so pypdf extracted no text). This computes them from the
    actual serialized bytes, producing a PDF whose text pypdf can extract —
    which is what the loader tests need.
    """
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, then per page a Page obj + a Contents stream obj,
    # plus one shared Font object at the end.
    n_pages = len(page_texts)
    page_obj_nums = [3 + i * 2 for i in range(n_pages)]
    content_obj_nums = [4 + i * 2 for i in range(n_pages)]
    font_obj_num = 3 + n_pages * 2

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = b" ".join(b"%d 0 R" % n for n in page_obj_nums)
    objects.append(
        b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, n_pages)
    )

    for i, text in enumerate(page_texts):
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 %d 0 R >> >> "
            b"/Contents %d 0 R >>" % (font_obj_num, content_obj_nums[i])
        )
        stream = (
            b"BT /F1 12 Tf 72 720 Td (" + text.encode("latin-1") + b") Tj ET"
        )
        objects.append(
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        )

    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )

    # Serialize with a running byte offset so the xref table is exact.
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % idx + body + b"\nendobj\n"

    xref_pos = len(out)
    n_objs = len(objects) + 1  # +1 for the free object 0
    out += b"xref\n0 %d\n" % n_objs
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % n_objs
    out += b"startxref\n%d\n%%%%EOF" % xref_pos
    return bytes(out)


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """
    Return valid single-page PDF bytes with extractable text.

    Built with correct xref offsets so pypdf can both validate the file
    and extract its text ("Hello World from a test PDF").
    """
    return _build_pdf(["Hello World from a test PDF"])


@pytest.fixture
def non_pdf_bytes() -> bytes:
    """Return bytes that are NOT a valid PDF (for rejection tests)."""
    return b"This is just plain text, not a PDF."


@pytest.fixture
def env_override(tmp_dir):
    """
    Set environment variables for testing and restore after.

    Uses a temp directory for vector DB and PDF storage so tests
    never touch production data.
    """
    overrides = {
        "OPENAI_API_KEY": "sk-test-key-not-real",
        "LLM_PROVIDER": "openai",
        "MODEL_NAME": "gpt-4o-mini",
        "EMBEDDING_PROVIDER": "openai",
        "EMBEDDING_MODEL": "text-embedding-3-small",
        "VECTOR_DB_PATH": str(tmp_dir / "chroma_db"),
        "CHUNK_SIZE": "500",
        "CHUNK_OVERLAP": "50",
        "TOP_K": "3",
        "MAX_UPLOAD_SIZE_MB": "10",
        "LOG_LEVEL": "WARNING",
    }
    original = {}
    for key, value in overrides.items():
        original[key] = os.environ.get(key)
        os.environ[key] = value

    yield overrides

    # Restore
    for key, orig_value in original.items():
        if orig_value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = orig_value

    # Clear the lru_cache so next test gets fresh settings
    from app.config import get_settings
    get_settings.cache_clear()
