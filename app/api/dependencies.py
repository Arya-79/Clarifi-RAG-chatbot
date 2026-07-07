"""
FastAPI dependency injection providers.

Centralizes service instantiation so route handlers receive
fully-configured services via Depends(). This keeps routes
thin and testable — swap in mocks by overriding dependencies.
"""

from functools import lru_cache

from app.rag.chain import RAGChain, get_rag_chain
from app.rag.history import ChatHistoryManager, get_history_manager
from app.services.document_service import DocumentService
from app.services.vectorstore_service import VectorStoreService, get_vectorstore_service


@lru_cache()
def get_document_service() -> DocumentService:
    """Return a cached DocumentService singleton."""
    return DocumentService()


def get_vs_service() -> VectorStoreService:
    """Return the VectorStoreService singleton."""
    return get_vectorstore_service()


def get_chain() -> RAGChain:
    """Return the RAGChain singleton."""
    return get_rag_chain()


def get_chat_history() -> ChatHistoryManager:
    """Return the ChatHistoryManager singleton."""
    return get_history_manager()
