"""
Document text splitting module.

Uses RecursiveCharacterTextSplitter to break documents into chunks
that respect natural text boundaries (paragraphs, sentences, words).
Preserves and enriches metadata through the splitting process so
every chunk is traceable back to its source page.
"""

import time

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentSplitter:
    """
    Splits loaded PDF pages into overlapping chunks suitable for embedding.

    The splitter uses a hierarchy of separators:
    1. Double newline (paragraph breaks)
    2. Single newline (line breaks)
    3. Period + space (sentence boundaries)
    4. Space (word boundaries)
    5. Empty string (character-level, last resort)

    This hierarchy ensures chunks break at the most natural boundary
    possible, producing semantically coherent pieces of text.
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
            add_start_index=True,  # Track character offset in metadata
        )

    @property
    def chunk_size(self) -> int:
        return self._settings.chunk_size

    @property
    def chunk_overlap(self) -> int:
        return self._settings.chunk_overlap

    def split(self, documents: list[Document]) -> list[Document]:
        """
        Split a list of page-level Documents into smaller chunks.

        Each output chunk inherits the metadata from its parent page
        and gains additional fields:
        - chunk_index: position of this chunk within the overall document
        - start_index: character offset within the original page text

        Args:
            documents: Page-level Documents from PDFDocumentLoader.

        Returns:
            List of chunk-level Documents ready for embedding.
        """
        if not documents:
            return []

        start_time = time.perf_counter()

        chunks = self._splitter.split_documents(documents)

        # Enrich each chunk with a sequential index
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        elapsed = time.perf_counter() - start_time

        # Gather stats for logging
        source = documents[0].metadata.get("source", "unknown")
        doc_id = documents[0].metadata.get("document_id", "unknown")
        page_count = len(documents)
        chunk_lengths = [len(c.page_content) for c in chunks]
        avg_len = sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0

        logger.info(
            "documents_split",
            document_id=doc_id,
            source=source,
            input_pages=page_count,
            output_chunks=len(chunks),
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            avg_chunk_length=round(avg_len, 1),
            min_chunk_length=min(chunk_lengths) if chunk_lengths else 0,
            max_chunk_length=max(chunk_lengths) if chunk_lengths else 0,
            elapsed_seconds=round(elapsed, 3),
        )

        return chunks

    def split_text(self, text: str) -> list[str]:
        """
        Split a raw text string into chunks (without Document wrapping).

        Useful for testing or processing non-PDF text.
        """
        return self._splitter.split_text(text)
