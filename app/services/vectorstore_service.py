"""
Vector store service — application-level facade.

Manages the singleton lifecycle of the embedding model, vector store,
and retriever. Provides dependency-injection-friendly access via
get_vectorstore_service().

This is the service the API layer interacts with — it hides the
details of embedding providers and ChromaDB internals behind a
simple interface: add chunks, search, delete.
"""

from functools import lru_cache

from langchain_core.documents import Document

from app.config import RetrievalStrategy, get_settings
from app.rag.embeddings import get_embedding_model
from app.rag.retriever import DocumentRetriever
from app.rag.vectorstore import VectorStoreManager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreService:
    """
    High-level service for vector store operations.

    Wraps VectorStoreManager and DocumentRetriever into a single
    interface used by API routes and other services.
    """

    def __init__(self):
        settings = get_settings()
        embedding_model = get_embedding_model()
        self._store_manager = VectorStoreManager(
            embedding_model=embedding_model,
            settings=settings,
        )
        self._retriever = DocumentRetriever(
            vector_store=self._store_manager,
            settings=settings,
        )

    @property
    def store_manager(self) -> VectorStoreManager:
        """Access the underlying vector store manager."""
        return self._store_manager

    @property
    def retriever(self) -> DocumentRetriever:
        """Access the document retriever."""
        return self._retriever

    def index_chunks(self, chunks: list[Document]) -> list[str]:
        """
        Embed and index document chunks into the vector store.

        Args:
            chunks: Pre-split Document chunks with metadata.

        Returns:
            List of vector IDs assigned to the chunks.
        """
        if not chunks:
            logger.info("no_chunks_to_index")
            return []

        doc_id = chunks[0].metadata.get("document_id", "unknown")
        logger.info(
            "indexing_chunks",
            document_id=doc_id,
            chunk_count=len(chunks),
        )
        return self._store_manager.add_documents(chunks)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
        strategy: RetrievalStrategy | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        source_filename: str | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Search for relevant chunks matching a query.

        Args:
            query: The search query.
            top_k: Number of results (defaults to config).
            document_id: Restrict to a specific document.
            strategy: Override retrieval strategy.
            page_start: Only include chunks from this page onward.
            page_end: Only include chunks up to this page.
            source_filename: Filter by source filename (partial match).

        Returns:
            List of (Document, score) tuples sorted by relevance.
        """
        return self._retriever.retrieve(
            query=query,
            top_k=top_k,
            document_id=document_id,
            strategy=strategy,
            page_start=page_start,
            page_end=page_end,
            source_filename=source_filename,
        )

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks for a document. Returns count deleted."""
        return self._store_manager.delete_document(document_id)

    def get_total_chunks(self) -> int:
        """Return total chunk count across all documents."""
        return self._store_manager.get_document_count()

    def health_check(self) -> dict:
        """Return vector store health info."""
        return self._store_manager.health_check()


@lru_cache()
def get_vectorstore_service() -> VectorStoreService:
    """
    Return a cached VectorStoreService singleton.

    The service (and its underlying ChromaDB connection) is created
    once and reused for the application's lifetime.
    """
    return VectorStoreService()
