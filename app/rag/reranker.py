"""
Cross-encoder reranking module.

After initial retrieval (which is fast but approximate), a cross-encoder
scores each (query, chunk) pair more accurately. This dramatically
improves retrieval precision at the cost of slightly higher latency.

The cross-encoder sees the full query and document together (unlike
bi-encoders which embed them separately), so it captures fine-grained
relevance signals that embedding similarity misses.

Supports two backends:
1. Local SentenceTransformers CrossEncoder (default, no API cost)
2. Cohere Rerank API (higher quality, requires API key)
"""

import time
from enum import Enum
from typing import Optional

from langchain_core.documents import Document

from app.utils.logger import get_logger

logger = get_logger(__name__)


class RerankerBackend(str, Enum):
    CROSS_ENCODER = "cross-encoder"
    NONE = "none"


class CrossEncoderReranker:
    """
    Reranks retrieved documents using a cross-encoder model.

    Loads a lightweight cross-encoder model locally and scores
    each (query, document) pair. Results are re-sorted by the
    cross-encoder score, and optionally filtered by a minimum
    relevance threshold.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
    ):
        self._model_name = model_name
        self._model = None  # Lazy load
        self._device = device

    def _load_model(self):
        """Lazy-load the cross-encoder model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self._model_name,
                    device=self._device,
                )
                logger.info(
                    "cross_encoder_loaded",
                    model=self._model_name,
                    device=self._device,
                )
            except ImportError:
                logger.warning(
                    "sentence_transformers_not_installed",
                    msg="Install sentence-transformers for cross-encoder reranking.",
                )
                raise
            except Exception as e:
                logger.error("cross_encoder_load_failed", error=str(e))
                raise

    def rerank(
        self,
        query: str,
        documents: list[tuple[Document, float]],
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> list[tuple[Document, float]]:
        """
        Rerank documents using the cross-encoder.

        Args:
            query: The user's search query.
            documents: List of (Document, initial_score) tuples from retrieval.
            top_k: Return only the top K reranked results.
            min_score: Filter out documents below this score.

        Returns:
            Reranked list of (Document, cross_encoder_score) tuples.
        """
        if not documents:
            return []

        self._load_model()
        start_time = time.perf_counter()

        # Prepare pairs for cross-encoder
        pairs = [(query, doc.page_content) for doc, _ in documents]

        # Score all pairs
        scores = self._model.predict(pairs)

        # Pair documents with new scores
        scored = [
            (doc, float(score))
            for (doc, _), score in zip(documents, scores)
        ]

        # Filter by minimum score
        if min_score is not None:
            scored = [(doc, s) for doc, s in scored if s >= min_score]

        # Sort by cross-encoder score (descending)
        scored.sort(key=lambda x: x[1], reverse=True)

        # Trim to top_k
        if top_k is not None:
            scored = scored[:top_k]

        elapsed = time.perf_counter() - start_time
        logger.info(
            "reranking_complete",
            input_count=len(documents),
            output_count=len(scored),
            top_k=top_k,
            elapsed_seconds=round(elapsed, 3),
        )

        return scored


class RerankerFactory:
    """Factory for creating reranker instances."""

    _instance: Optional[CrossEncoderReranker] = None

    @classmethod
    def get_reranker(
        cls,
        backend: RerankerBackend = RerankerBackend.CROSS_ENCODER,
    ) -> Optional[CrossEncoderReranker]:
        """
        Return a reranker instance or None if disabled.

        Uses a singleton pattern — the cross-encoder model is heavy
        and should be loaded only once.
        """
        if backend == RerankerBackend.NONE:
            return None

        if cls._instance is None:
            cls._instance = CrossEncoderReranker()

        return cls._instance
