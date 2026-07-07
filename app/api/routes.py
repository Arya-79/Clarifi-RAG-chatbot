"""
API route handlers.

All endpoints are thin — they validate input, delegate to services,
and format output. Business logic lives in the service and RAG layers.

Endpoints:
    POST   /upload              Upload and index a PDF (sync)
    POST   /upload/async        Upload and index a PDF (background)
    GET    /tasks/{id}          Poll background task status
    GET    /tasks               List background tasks
    GET    /documents           List all indexed documents
    GET    /documents/{id}      Get a specific document's metadata
    DELETE /documents/{id}      Delete a document and its vectors
    POST   /chat                Ask a question (full response)
    POST   /chat/stream         Ask a question (streaming SSE)
    GET    /health              Health check
"""

import uuid

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import StreamingResponse

from app.api.dependencies import (
    get_chain,
    get_chat_history,
    get_document_service,
    get_vs_service,
)
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    UploadResponse,
)
from app.config import get_settings
from app.rag.chain import RAGChain
from app.rag.history import ChatHistoryManager
from app.services.background import get_background_manager
from app.services.document_service import DocumentService
from app.services.vectorstore_service import VectorStoreService
from app.utils.exceptions import InvalidFileError
from app.utils.file_utils import sanitize_filename, validate_file_size, validate_pdf_content
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


# =========================================================================
# Document Upload
# =========================================================================

@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=201,
    tags=["Documents"],
    summary="Upload and index a PDF document",
    description=(
        "Upload a PDF file to be processed, chunked, embedded, and stored "
        "in the vector database. Duplicate uploads (same content) are "
        "detected automatically and skip re-indexing."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file type"},
        413: {"model": ErrorResponse, "description": "File too large"},
        422: {"model": ErrorResponse, "description": "PDF processing error"},
    },
)
async def upload_document(
    file: UploadFile = File(
        ...,
        description="A PDF file to index. Max size configured via MAX_UPLOAD_SIZE_MB.",
    ),
    doc_service: DocumentService = Depends(get_document_service),
    vs_service: VectorStoreService = Depends(get_vs_service),
):
    """Upload a PDF, extract text, chunk it, embed it, and index it."""

    # Validate content type
    if file.content_type and file.content_type != "application/pdf":
        # Some clients don't set content_type, so only reject if explicitly wrong
        if "pdf" not in (file.content_type or "").lower():
            raise InvalidFileError(
                f"Expected a PDF file, got '{file.content_type}'."
            )

    # Read file content
    content = await file.read()
    filename = file.filename or "document.pdf"

    logger.info(
        "upload_received",
        filename=filename,
        size_bytes=len(content),
        content_type=file.content_type,
    )

    # Ingest: validate → store → extract → chunk
    doc_info, chunks = await doc_service.ingest_document(content, filename)

    # Index chunks in vector store (skipped if already indexed)
    if chunks:
        vs_service.index_chunks(chunks)
        message = f"Document '{doc_info.filename}' uploaded and indexed successfully."
    else:
        message = (
            f"Document '{doc_info.filename}' was already indexed. "
            "Skipping re-indexing."
        )

    return UploadResponse(message=message, document=doc_info)


# =========================================================================
# Document Management
# =========================================================================

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
    summary="List all indexed documents",
    description="Returns metadata for every document currently indexed in the vector store.",
)
async def list_documents(
    doc_service: DocumentService = Depends(get_document_service),
):
    """List all indexed documents with their metadata."""
    documents = doc_service.list_documents()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get(
    "/documents/{document_id}",
    response_model=DocumentInfo,
    tags=["Documents"],
    summary="Get document metadata",
    responses={404: {"model": ErrorResponse, "description": "Not found"}},
)
async def get_document(
    document_id: str,
    doc_service: DocumentService = Depends(get_document_service),
):
    """Get metadata for a specific indexed document."""
    return doc_service.get_document(document_id)


@router.delete(
    "/documents/{document_id}",
    response_model=DeleteResponse,
    tags=["Documents"],
    summary="Delete an indexed document",
    description=(
        "Removes the document's PDF, metadata, and all associated "
        "vector embeddings from the store."
    ),
    responses={404: {"model": ErrorResponse, "description": "Not found"}},
)
async def delete_document(
    document_id: str,
    doc_service: DocumentService = Depends(get_document_service),
    vs_service: VectorStoreService = Depends(get_vs_service),
):
    """Delete a document and all its vectors."""
    # Delete from document service (PDF + metadata)
    doc_info = doc_service.delete_document(document_id)

    # Delete vectors
    deleted_count = vs_service.delete_document(document_id)
    logger.info(
        "document_fully_deleted",
        document_id=document_id,
        vectors_deleted=deleted_count,
    )

    return DeleteResponse(
        message=(
            f"Document '{doc_info.filename}' deleted successfully "
            f"({deleted_count} vector chunks removed)."
        ),
        document_id=document_id,
    )


# =========================================================================
# Chat
# =========================================================================

@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Ask a question about indexed documents",
    description=(
        "Submit a question and receive a grounded answer with source "
        "citations. Supports multi-turn conversations via session_id "
        "and document-scoped queries via document_id."
    ),
    responses={
        502: {"model": ErrorResponse, "description": "LLM inference failed"},
    },
)
async def chat(
    request: ChatRequest,
    rag_chain: RAGChain = Depends(get_chain),
):
    """Process a question through the RAG pipeline and return an answer."""
    logger.info(
        "chat_request",
        question_length=len(request.question),
        session_id=request.session_id,
        document_id=request.document_id,
    )

    # Extract metadata filters if provided
    page_start = request.filters.page_start if request.filters else None
    page_end = request.filters.page_end if request.filters else None
    source_filename = request.filters.source_filename if request.filters else None

    response, session_id = await rag_chain.answer(
        question=request.question,
        session_id=request.session_id,
        document_id=request.document_id,
        top_k=request.top_k,
        strategy=request.strategy,
        page_start=page_start,
        page_end=page_end,
        source_filename=source_filename,
    )

    return response


@router.post(
    "/chat/stream",
    tags=["Chat"],
    summary="Ask a question with streaming response",
    description=(
        "Same as /chat but streams the answer via Server-Sent Events (SSE). "
        "Events: 'sources' (metadata), 'token' (answer chunks), 'done' (completion)."
    ),
)
async def chat_stream(
    request: ChatRequest,
    rag_chain: RAGChain = Depends(get_chain),
):
    """Stream a RAG answer via Server-Sent Events."""

    async def event_generator():
        async for chunk in rag_chain.stream_answer(
            question=request.question,
            session_id=request.session_id,
            document_id=request.document_id,
        ):
            yield f"data: {chunk}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


# =========================================================================
# Background Upload (async processing)
# =========================================================================

@router.post(
    "/upload/async",
    tags=["Documents"],
    status_code=202,
    summary="Upload PDF for background indexing",
    description=(
        "Upload a PDF and process it in the background. Returns immediately "
        "with a task ID. Poll GET /tasks/{task_id} for status."
    ),
)
async def upload_document_async(
    file: UploadFile = File(...),
    doc_service: DocumentService = Depends(get_document_service),
    vs_service: VectorStoreService = Depends(get_vs_service),
):
    """Upload a PDF for background processing."""
    if file.content_type and "pdf" not in (file.content_type or "").lower():
        raise InvalidFileError(
            f"Expected a PDF file, got '{file.content_type}'."
        )

    content = await file.read()
    filename = file.filename or "document.pdf"

    # Quick validation before queuing
    validate_file_size(len(content))
    validate_pdf_content(content)
    safe_name = sanitize_filename(filename)

    task_id = str(uuid.uuid4())
    manager = get_background_manager()
    task = manager.schedule_indexing(
        task_id=task_id,
        content=content,
        filename=safe_name,
        doc_service=doc_service,
        vs_service=vs_service,
    )

    return {
        "message": f"Document '{safe_name}' queued for background indexing.",
        "task_id": task_id,
        "status_url": f"/api/v1/tasks/{task_id}",
    }


@router.get(
    "/tasks/{task_id}",
    tags=["Tasks"],
    summary="Get background task status",
)
async def get_task_status(task_id: str):
    """Poll the status of a background indexing task."""
    manager = get_background_manager()
    task = manager.get_task(task_id)
    if not task:
        return {"error": "Task not found", "task_id": task_id}
    return task.to_dict()


@router.get(
    "/tasks",
    tags=["Tasks"],
    summary="List background tasks",
)
async def list_tasks():
    """List all background indexing tasks."""
    manager = get_background_manager()
    tasks = manager.list_tasks()
    return {"tasks": [t.to_dict() for t in tasks], "total": len(tasks)}


# =========================================================================
# Health
# =========================================================================

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
    description="Returns application health status and configuration summary.",
)
async def health_check(
    vs_service: VectorStoreService = Depends(get_vs_service),
):
    """Return health status with configuration info."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        llm_provider=settings.llm_provider.value,
        embedding_provider=settings.embedding_provider.value,
        documents_indexed=vs_service.get_total_chunks(),
    )
