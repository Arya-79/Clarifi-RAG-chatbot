"""
Pydantic schemas for API request and response bodies.

Separating schemas from route handlers keeps the API layer clean
and makes the contract explicit for Swagger/OpenAPI documentation.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class MetadataFilter(BaseModel):
    """Optional metadata filters for retrieval."""

    page_start: Optional[int] = Field(
        default=None,
        ge=1,
        description="Include only chunks from this page onward.",
    )
    page_end: Optional[int] = Field(
        default=None,
        ge=1,
        description="Include only chunks up to this page.",
    )
    source_filename: Optional[str] = Field(
        default=None,
        description="Filter by original filename (partial match).",
    )


class ChatRequest(BaseModel):
    """Request body for the /chat endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question about the indexed documents.",
        examples=["What are the key findings in chapter 3?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for conversation continuity. "
        "Omit to start a new conversation.",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Restrict retrieval to a specific document. "
        "Omit to search across all indexed documents.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=50,
        description="Override the number of chunks to retrieve.",
    )
    strategy: Optional[str] = Field(
        default=None,
        description="Override retrieval strategy: 'similarity', 'mmr', or 'hybrid'.",
    )
    filters: Optional[MetadataFilter] = Field(
        default=None,
        description="Optional metadata filters for retrieval.",
    )


class SourceChunk(BaseModel):
    """A single retrieved source chunk returned with an answer."""

    page: int = Field(description="1-based page number from the PDF.")
    content: str = Field(description="The text content of the chunk.")
    score: Optional[float] = Field(
        default=None, description="Relevance score (higher is better)."
    )


class ChatResponse(BaseModel):
    """Response body for the /chat endpoint."""

    answer: str = Field(description="The LLM-generated answer.")
    sources: list[SourceChunk] = Field(
        description="Source chunks used to generate the answer."
    )
    session_id: str = Field(
        description="Session ID for follow-up questions."
    )


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

class DocumentInfo(BaseModel):
    """Metadata about an indexed document."""

    id: str = Field(description="Unique document identifier (content hash).")
    filename: str = Field(description="Original sanitized filename.")
    page_count: int = Field(description="Total pages in the PDF.")
    chunk_count: int = Field(description="Number of chunks indexed.")
    indexed_at: datetime = Field(description="When the document was indexed.")
    file_size_bytes: int = Field(description="File size in bytes.")


class DocumentListResponse(BaseModel):
    """Response body for GET /documents."""

    documents: list[DocumentInfo]
    total: int


class UploadResponse(BaseModel):
    """Response body for POST /upload."""

    message: str
    document: DocumentInfo


class DeleteResponse(BaseModel):
    """Response body for DELETE /documents/{id}."""

    message: str
    document_id: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str = "ok"
    version: str = "1.0.0"
    llm_provider: str
    embedding_provider: str
    documents_indexed: int


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """Standard error response body."""

    detail: str
    error_type: Optional[str] = None
