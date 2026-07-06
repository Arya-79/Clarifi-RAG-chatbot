"""
File validation and sanitization utilities.

Handles upload validation, filename sanitization, and deduplication
checks for the document ingestion pipeline.
"""

import hashlib
import re
from pathlib import Path

from app.config import get_settings
from app.utils.exceptions import FileTooLargeError, InvalidFileError

# PDF magic bytes (first 5 bytes of any valid PDF)
PDF_MAGIC = b"%PDF-"


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename for safe filesystem storage.

    Strips path traversal components, replaces unsafe characters,
    and ensures the result is a non-empty, reasonable-length string.
    """
    # Strip directory components
    name = Path(filename).name

    # Replace unsafe characters with underscores
    name = re.sub(r"[^\w\-.]", "_", name)

    # Collapse multiple underscores
    name = re.sub(r"_+", "_", name).strip("_")

    # Ensure it ends with .pdf
    if not name.lower().endswith(".pdf"):
        name += ".pdf"

    # Truncate if too long (keep extension)
    max_len = 200
    if len(name) > max_len:
        stem = name[: max_len - 4]
        name = stem + ".pdf"

    return name or "document.pdf"


def validate_pdf_content(content: bytes) -> None:
    """
    Validate that the uploaded bytes are actually a PDF.

    Checks the magic bytes header — this is a fast pre-check
    before attempting full PDF parsing.
    """
    if not content or len(content) < len(PDF_MAGIC):
        raise InvalidFileError("File is empty or too small to be a valid PDF.")

    if not content[:5].startswith(PDF_MAGIC):
        raise InvalidFileError(
            "File does not appear to be a valid PDF (invalid header)."
        )


def validate_file_size(size_bytes: int) -> None:
    """Raise FileTooLargeError if the file exceeds the configured limit."""
    settings = get_settings()
    if size_bytes > settings.max_upload_size_bytes:
        limit_mb = settings.max_upload_size_mb
        actual_mb = round(size_bytes / (1024 * 1024), 1)
        raise FileTooLargeError(
            f"File size ({actual_mb} MB) exceeds the {limit_mb} MB limit."
        )


def compute_file_hash(content: bytes) -> str:
    """
    Compute a SHA-256 hash of the file content.

    Used to detect duplicate uploads and skip re-indexing when
    the same PDF is uploaded again.
    """
    return hashlib.sha256(content).hexdigest()
