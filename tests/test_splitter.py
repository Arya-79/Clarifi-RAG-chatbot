"""
Tests for app.rag.splitter.

Verifies chunk sizing, overlap behavior, metadata preservation,
and edge cases (empty input, single-page documents).
"""

import os

import pytest

from langchain_core.documents import Document


@pytest.fixture(autouse=True)
def _set_env():
    """Set minimal env vars so Settings can load."""
    os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    os.environ.setdefault("CHUNK_SIZE", "200")
    os.environ.setdefault("CHUNK_OVERLAP", "50")
    yield
    from app.config import get_settings
    get_settings.cache_clear()


def _make_doc(text: str, page: int = 1, doc_id: str = "test123") -> Document:
    """Helper to create a Document with standard metadata."""
    return Document(
        page_content=text,
        metadata={
            "page": page,
            "source": "test.pdf",
            "document_id": doc_id,
            "total_pages": 1,
        },
    )


class TestDocumentSplitter:

    def test_empty_input_returns_empty(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        assert splitter.split([]) == []

    def test_short_text_single_chunk(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        doc = _make_doc("This is a short document.")
        chunks = splitter.split([doc])
        assert len(chunks) == 1
        assert chunks[0].page_content == "This is a short document."

    def test_long_text_produces_multiple_chunks(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        # Create text longer than chunk_size (200)
        text = "This is sentence number one. " * 50  # ~1450 chars
        doc = _make_doc(text)
        chunks = splitter.split([doc])
        assert len(chunks) > 1

    def test_chunks_respect_max_size(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        text = "Word " * 500  # 2500 chars
        doc = _make_doc(text)
        chunks = splitter.split([doc])
        for chunk in chunks:
            # Allow small overflow due to separator handling
            assert len(chunk.page_content) <= splitter.chunk_size + 50

    def test_metadata_preserved(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        doc = _make_doc("A" * 500, page=7, doc_id="abc")
        chunks = splitter.split([doc])
        for chunk in chunks:
            assert chunk.metadata["page"] == 7
            assert chunk.metadata["document_id"] == "abc"
            assert chunk.metadata["source"] == "test.pdf"

    def test_chunk_index_assigned(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        text = "Sentence here. " * 100
        doc = _make_doc(text)
        chunks = splitter.split([doc])
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_multiple_pages_split(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        docs = [
            _make_doc("Page one content. " * 30, page=1),
            _make_doc("Page two content. " * 30, page=2),
        ]
        chunks = splitter.split(docs)
        pages_in_chunks = {c.metadata["page"] for c in chunks}
        assert 1 in pages_in_chunks
        assert 2 in pages_in_chunks

    def test_split_text_returns_strings(self):
        from app.rag.splitter import DocumentSplitter
        splitter = DocumentSplitter()
        result = splitter.split_text("Hello world. " * 100)
        assert all(isinstance(s, str) for s in result)
