"""
PDF document loading module.

Extracts text from PDF files using PyPDFLoader and enriches each page
with metadata (page number, source filename, document ID). Handles
corrupted, empty, and password-protected PDFs gracefully.
"""

from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from app.utils.exceptions import EmptyDocumentError, PDFProcessingError
from app.utils.logger import get_logger

logger = get_logger(__name__)


class PDFDocumentLoader:
    """
    Loads and parses PDF files into LangChain Document objects.

    Each page becomes a separate Document with metadata including:
    - page: 1-based page number
    - source: original filename
    - document_id: unique hash identifier
    - total_pages: total page count in the PDF
    """

    def load(
        self,
        file_path: Path,
        document_id: str,
        original_filename: str,
    ) -> list[Document]:
        """
        Load a PDF file and return a list of Documents (one per page).

        Args:
            file_path: Path to the PDF file on disk.
            document_id: Unique identifier (content hash) for this document.
            original_filename: The sanitized original filename.

        Returns:
            List of Document objects with page text and metadata.

        Raises:
            PDFProcessingError: If the PDF cannot be parsed.
            EmptyDocumentError: If no text can be extracted.
        """
        logger.info(
            "loading_pdf",
            file_path=str(file_path),
            document_id=document_id,
            filename=original_filename,
        )

        try:
            loader = PyPDFLoader(str(file_path))
            raw_pages = loader.load()
        except Exception as e:
            logger.error(
                "pdf_load_failed",
                file_path=str(file_path),
                error=str(e),
            )
            raise PDFProcessingError(
                f"Failed to parse PDF '{original_filename}': {e}"
            ) from e

        if not raw_pages:
            raise EmptyDocumentError(
                f"PDF '{original_filename}' contains no pages."
            )

        total_pages = len(raw_pages)
        documents: list[Document] = []

        for i, page in enumerate(raw_pages):
            page_text = page.page_content.strip()

            # Skip completely blank pages
            if not page_text:
                logger.debug("skipping_blank_page", page=i + 1)
                continue

            # Clean up excessive whitespace while preserving paragraph breaks
            page_text = self._clean_text(page_text)

            doc = Document(
                page_content=page_text,
                metadata={
                    "page": i + 1,  # 1-based for user display
                    "source": original_filename,
                    "document_id": document_id,
                    "total_pages": total_pages,
                },
            )
            documents.append(doc)

        if not documents:
            raise EmptyDocumentError(
                f"PDF '{original_filename}' has {total_pages} page(s) "
                "but none contain extractable text."
            )

        logger.info(
            "pdf_loaded",
            filename=original_filename,
            total_pages=total_pages,
            pages_with_text=len(documents),
        )

        return documents

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Normalize whitespace in extracted PDF text.

        PDF extraction often produces excessive spaces and inconsistent
        line breaks. This keeps paragraph breaks (double newlines) but
        collapses runs of spaces and single newlines within paragraphs.
        """
        import re

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Collapse runs of 3+ newlines into double newlines (paragraph break)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Within a single paragraph, collapse single newlines into spaces
        # (PDF extractors often break lines at column width)
        lines = text.split("\n\n")
        cleaned_paragraphs = []
        for paragraph in lines:
            # Collapse internal single newlines and multiple spaces
            p = re.sub(r"\s+", " ", paragraph).strip()
            if p:
                cleaned_paragraphs.append(p)

        return "\n\n".join(cleaned_paragraphs)

    def get_page_count(self, file_path: Path) -> Optional[int]:
        """
        Return the page count of a PDF without loading all text.

        Useful for quick metadata checks. Returns None if the file
        cannot be read.
        """
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(file_path))
            return len(reader.pages)
        except Exception:
            return None
