"""
Vector store management using ChromaDB.

Wraps ChromaDB with LangChain's Chroma integration to provide:
- Persistent storage (survives restarts)
- Document-level add/delete operations
- Duplicate-aware upsert logic
- Collection statistics

The vector store is the long-term memory of the RAG system —
chunks live here after ingestion and are queried at retrieval time.
"""

import time
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings, get_settings
from app.utils.exceptions import VectorStoreError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ChromaDB collection name — all documents share one collection
COLLECTION_NAME = "rag_documents"


class VectorStoreManager:
    """
    Manages the ChromaDB vector store lifecycle.

    Provides a clean interface over ChromaDB for adding, querying,
    and deleting document chunks. Handles persistence automatically.
    """

    def __init__(
        self,
        embedding_model: Embeddings,
        settings: Settings | None = None,
    ):
        self._settings = settings or get_settings()
        self._embedding_model = embedding_model
        self._persist_dir = str(
            Path(self._settings.vector_db_path).resolve()
        )

        # Initialize ChromaDB with persistence
        try:
            self._store = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=self._embedding_model,
                persist_directory=self._persist_dir,
            )
            logger.info(
                "vectorstore_initialized",
                persist_dir=self._persist_dir,
                collection=COLLECTION_NAME,
            )
        except Exception as e:
            logger.error("vectorstore_init_failed", error=str(e))
            raise VectorStoreError(
                f"Failed to initialize vector store: {e}"
            ) from e

    @property
    def store(self) -> Chroma:
        """Direct access to the underlying Chroma instance."""
        return self._store

    def add_documents(self, chunks: list[Document]) -> list[str]:
        """
        Add document chunks to the vector store.

        Each chunk is assigned a deterministic ID based on its
        document_id and chunk_index to enable idempotent upserts.

        Args:
            chunks: List of Document chunks with metadata.

        Returns:
            List of vector IDs that were added.

        Raises:
            VectorStoreError: If the operation fails.
        """
        if not chunks:
            return []

        start_time = time.perf_counter()
        doc_id = chunks[0].metadata.get("document_id", "unknown")

        # Generate deterministic IDs for idempotent upsert
        ids = [
            f"{chunk.metadata.get('document_id', 'unknown')}_"
            f"{chunk.metadata.get('chunk_index', i)}"
            for i, chunk in enumerate(chunks)
        ]

        try:
            self._store.add_documents(documents=chunks, ids=ids)
            elapsed = time.perf_counter() - start_time

            logger.info(
                "chunks_added_to_vectorstore",
                document_id=doc_id,
                chunk_count=len(chunks),
                elapsed_seconds=round(elapsed, 3),
            )
            return ids

        except Exception as e:
            logger.error(
                "vectorstore_add_failed",
                document_id=doc_id,
                chunk_count=len(chunks),
                error=str(e),
            )
            raise VectorStoreError(
                f"Failed to add {len(chunks)} chunks to vector store: {e}"
            ) from e

    def delete_document(self, document_id: str) -> int:
        """
        Remove all chunks belonging to a specific document.

        Args:
            document_id: The document's unique identifier.

        Returns:
            Number of chunks deleted.

        Raises:
            VectorStoreError: If the operation fails.
        """
        try:
            # Query for all chunk IDs belonging to this document
            results = self._store.get(
                where={"document_id": document_id},
            )
            chunk_ids = results.get("ids", [])

            if not chunk_ids:
                logger.info(
                    "no_chunks_to_delete",
                    document_id=document_id,
                )
                return 0

            self._store.delete(ids=chunk_ids)

            logger.info(
                "chunks_deleted_from_vectorstore",
                document_id=document_id,
                deleted_count=len(chunk_ids),
            )
            return len(chunk_ids)

        except Exception as e:
            logger.error(
                "vectorstore_delete_failed",
                document_id=document_id,
                error=str(e),
            )
            raise VectorStoreError(
                f"Failed to delete chunks for document '{document_id}': {e}"
            ) from e

    def get_document_count(self) -> int:
        """Return the total number of chunks in the vector store."""
        try:
            collection = self._store._collection
            return collection.count()
        except Exception:
            return 0

    def get_document_ids(self) -> set[str]:
        """Return the set of unique document_ids currently stored."""
        try:
            results = self._store.get(include=[])
            if not results or not results.get("metadatas"):
                # Try to get metadatas
                results = self._store.get(include=["metadatas"])
            metadatas = results.get("metadatas", [])
            return {
                m.get("document_id")
                for m in metadatas
                if m and m.get("document_id")
            }
        except Exception:
            return set()

    def health_check(self) -> dict:
        """Return basic health info about the vector store."""
        try:
            count = self.get_document_count()
            return {
                "status": "ok",
                "collection": COLLECTION_NAME,
                "total_chunks": count,
                "persist_directory": self._persist_dir,
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }
