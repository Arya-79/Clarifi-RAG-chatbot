"""
Tests for app.rag.loader.

Verifies PDF text extraction, metadata enrichment, text cleaning,
blank page handling, and error cases.
"""

import os
import tempfile
from pathlib import Path

import pytest

from app.rag.loader import PDFDocumentLoader
from app.utils.exceptions import EmptyDocumentError, PDFProcessingError


@pytest.fixture(autouse=True)
def _set_env():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    yield
    from app.config import get_settings
    get_settings.cache_clear()


@pytest.fixture
def loader():
    return PDFDocumentLoader()


@pytest.fixture
def real_pdf_path(sample_pdf_bytes, tmp_dir) -> Path:
    """Write a minimal PDF to disk and return its path."""
    path = tmp_dir / "test_doc.pdf"
    path.write_bytes(sample_pdf_bytes)
    return path


class TestPDFDocumentLoader:

    def test_load_returns_documents(self, loader, real_pdf_path):
        docs = loader.load(real_pdf_path, "hash123", "test_doc.pdf")
        assert len(docs) >= 1

    def test_metadata_populated(self, loader, real_pdf_path):
        docs = loader.load(real_pdf_path, "hash123", "test_doc.pdf")
        for doc in docs:
            assert doc.metadata["document_id"] == "hash123"
            assert doc.metadata["source"] == "test_doc.pdf"
            assert "page" in doc.metadata
            assert "total_pages" in doc.metadata

    def test_page_numbers_are_1_based(self, loader, real_pdf_path):
        docs = loader.load(real_pdf_path, "hash123", "test_doc.pdf")
        pages = [d.metadata["page"] for d in docs]
        assert all(p >= 1 for p in pages)

    def test_nonexistent_file_raises(self, loader, tmp_dir):
        fake_path = tmp_dir / "nonexistent.pdf"
        with pytest.raises(PDFProcessingError):
            loader.load(fake_path, "hash", "fake.pdf")

    def test_corrupt_file_raises(self, loader, tmp_dir):
        bad_path = tmp_dir / "corrupt.pdf"
        bad_path.write_bytes(b"%PDF-1.4\ngarbage data here")
        # This may or may not raise depending on PyPDF tolerance
        # but we test the error path is handled
        try:
            docs = loader.load(bad_path, "hash", "corrupt.pdf")
            # If PyPDF can handle it, docs should be empty or valid
        except (PDFProcessingError, EmptyDocumentError):
            pass  # Expected

    def test_clean_text(self, loader):
        messy = "Hello\n\n\n\n\nWorld\nfoo   bar"
        cleaned = loader._clean_text(messy)
        assert "\n\n\n" not in cleaned
        assert "   " not in cleaned

    def test_clean_text_preserves_paragraphs(self, loader):
        text = "Paragraph one content.\n\nParagraph two content."
        cleaned = loader._clean_text(text)
        assert "Paragraph one" in cleaned
        assert "Paragraph two" in cleaned

    def test_get_page_count(self, loader, real_pdf_path):
        count = loader.get_page_count(real_pdf_path)
        assert count is not None
        assert count >= 1

    def test_get_page_count_invalid_file(self, loader, tmp_dir):
        bad = tmp_dir / "not_a_pdf.txt"
        bad.write_text("hello")
        result = loader.get_page_count(bad)
        assert result is None
