"""
Document management service.

Orchestrates the full document lifecycle: upload validation, storage,
text extraction, chunking, and metadata tracking. Acts as the bridge
between the API layer and the RAG pipeline components.

Storage decisions:
- Document metadata lives in the relational database, not a JSON file.
  A JSON file cannot be safely written by two processes at once and
  offers no querying, indexing, or pagination.
- The PDF bytes go to the configured storage backend (S3 in production,
  local disk in development) via the storage service.
"""

import time
from datetime import datetime, timezone
from pathlib import Path

from app.api.schemas import DocumentInfo
from app.config import Settings, get_settings
from app.db.repository import DocumentRepository
from app.db.session import session_scope
from app.rag.loader import PDFDocumentLoader
from app.rag.splitter import DocumentSplitter
from app.services.storage_service import get_storage
from app.utils.exceptions import DocumentNotFoundError
from app.utils.file_utils import (
    compute_file_hash,
    sanitize_filename,
    validate_file_size,
    validate_pdf_content,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _to_info(doc) -> DocumentInfo:
    """Map an ORM Document row to the API-facing DocumentInfo schema."""
    return DocumentInfo(
        id=doc.id,
        filename=doc.filename,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        indexed_at=doc.indexed_at,
        file_size_bytes=doc.file_size_bytes,
    )


class DocumentService:
    """
    Manages document storage, metadata, and the ingestion pipeline.

    Responsibilities:
    - Validate and store uploaded PDF files
    - Detect duplicate uploads via content hashing
    - Coordinate text extraction and chunking
    - Maintain document metadata in the relational database
    - Support document listing and deletion
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._loader = PDFDocumentLoader()
        self._splitter = DocumentSplitter(self._settings)
        self._storage = get_storage()
        self._pdf_dir = self._settings.pdf_storage_path
        self._pdf_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ingest_document(
        self, content: bytes, filename: str
    ) -> tuple[DocumentInfo, list]:
        """
        Validate, store, extract, and chunk a PDF document.

        Returns a tuple of (DocumentInfo, list[Document chunks]).
        The caller (API route) is responsible for passing the chunks
        to the vector store for embedding and indexing.

        If the document was already indexed (same content hash),
        returns the existing metadata and an empty chunk list to
        signal that re-embedding is unnecessary.

        Args:
            content: Raw PDF bytes from the upload.
            filename: Original filename from the upload.

        Returns:
            (DocumentInfo, chunks) — chunks is empty if already indexed.
        """
        start_time = time.perf_counter()

        # Step 1: Validate
        validate_file_size(len(content))
        validate_pdf_content(content)
        safe_name = sanitize_filename(filename)

        # Step 2: Deduplicate by content hash. Re-uploading the same
        # file is a no-op rather than a second copy of every vector.
        doc_id = compute_file_hash(content)
        with session_scope() as db:
            existing = DocumentRepository(db).get(doc_id)
            if existing:
                logger.info(
                    "document_already_indexed",
                    document_id=doc_id,
                    filename=safe_name,
                )
                return _to_info(existing), []

        # Step 3: Persist the PDF bytes (S3 in production, disk locally)
        storage_key = f"{doc_id}.pdf"
        storage_uri = self._storage.save(storage_key, content)

        # The loader needs a real file path, so keep a local copy for
        # parsing even when the canonical copy lives in S3.
        pdf_path = self._pdf_dir / storage_key
        if not pdf_path.exists():
            pdf_path.write_bytes(content)

        # Step 4: Load and extract text
        pages = self._loader.load(pdf_path, doc_id, safe_name)
        total_pages = pages[0].metadata.get("total_pages", len(pages))

        # Step 5: Split into chunks
        chunks = self._splitter.split(pages)

        # Step 6: Record metadata
        with session_scope() as db:
            row = DocumentRepository(db).upsert(
                document_id=doc_id,
                filename=safe_name,
                page_count=total_pages,
                chunk_count=len(chunks),
                file_size_bytes=len(content),
                storage_uri=storage_uri,
            )
            doc_info = _to_info(row)

        elapsed = time.perf_counter() - start_time
        logger.info(
            "document_ingested",
            document_id=doc_id,
            filename=safe_name,
            pages=total_pages,
            chunks=len(chunks),
            storage_uri=storage_uri,
            elapsed_seconds=round(elapsed, 3),
        )

        return doc_info, chunks

    def list_documents(self) -> list[DocumentInfo]:
        """Return metadata for all indexed documents, newest first."""
        with session_scope() as db:
            return [_to_info(d) for d in DocumentRepository(db).list_all()]

    def get_document(self, document_id: str) -> DocumentInfo:
        """
        Get metadata for a specific document.

        Raises DocumentNotFoundError if the document doesn't exist.
        """
        with session_scope() as db:
            doc = DocumentRepository(db).get(document_id)
            if not doc:
                raise DocumentNotFoundError(
                    f"No document found with ID '{document_id}'."
                )
            return _to_info(doc)

    def delete_document(self, document_id: str) -> DocumentInfo:
        """
        Delete a document's file and metadata.

        Returns the metadata of the deleted document.
        The caller is responsible for removing vectors from the store.

        Raises DocumentNotFoundError if the document doesn't exist.
        """
        doc_info = self.get_document(document_id)

        # Remove the stored PDF (S3 object or local file)
        try:
            self._storage.delete(f"{document_id}.pdf")
        except Exception as exc:
            # A missing object should not block metadata cleanup —
            # otherwise a half-deleted document is stuck forever.
            logger.warning(
                "storage_delete_failed", document_id=document_id, error=str(exc)
            )

        local_copy = self._pdf_dir / f"{document_id}.pdf"
        if local_copy.exists():
            local_copy.unlink()

        with session_scope() as db:
            DocumentRepository(db).delete(document_id)

        logger.info("document_deleted", document_id=document_id)
        return doc_info

    def document_exists(self, document_id: str) -> bool:
        """Check if a document is already indexed."""
        with session_scope() as db:
            return DocumentRepository(db).exists(document_id)
