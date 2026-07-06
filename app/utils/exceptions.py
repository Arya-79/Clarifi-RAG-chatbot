"""
Custom exception hierarchy for the RAG application.

Each exception maps to a specific HTTP status code and provides structured
error information for the API error handler.
"""

from typing import Optional


class RAGException(Exception):
    """Base exception for all RAG application errors."""

    status_code: int = 500
    detail: str = "An internal error occurred."

    def __init__(self, detail: Optional[str] = None):
        self.detail = detail or self.__class__.detail
        super().__init__(self.detail)


class PDFProcessingError(RAGException):
    """Raised when PDF extraction or parsing fails."""

    status_code = 422
    detail = "Failed to process the uploaded PDF."


class InvalidFileError(RAGException):
    """Raised when the uploaded file is not a valid PDF."""

    status_code = 400
    detail = "The uploaded file is not a valid PDF."


class FileTooLargeError(RAGException):
    """Raised when the uploaded file exceeds the size limit."""

    status_code = 413
    detail = "The uploaded file exceeds the maximum allowed size."


class EmptyDocumentError(RAGException):
    """Raised when the PDF contains no extractable text."""

    status_code = 422
    detail = "The PDF contains no extractable text."


class DocumentNotFoundError(RAGException):
    """Raised when a requested document does not exist."""

    status_code = 404
    detail = "Document not found."


class VectorStoreError(RAGException):
    """Raised when vector database operations fail."""

    status_code = 500
    detail = "Vector store operation failed."


class EmbeddingError(RAGException):
    """Raised when embedding generation fails."""

    status_code = 500
    detail = "Failed to generate embeddings."


class LLMError(RAGException):
    """Raised when the LLM call fails."""

    status_code = 502
    detail = "LLM inference failed."


class ConfigurationError(RAGException):
    """Raised when required configuration is missing or invalid."""

    status_code = 500
    detail = "Application configuration error."
