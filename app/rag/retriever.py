"""
Document retrieval module.

Provides three retrieval strategies:
1. Similarity search — pure vector cosine similarity (fast, default)
2. MMR (Maximal Marginal Relevance) — balances relevance with diversity
3. Hybrid — combines BM25 keyword search with vector similarity
   using Reciprocal Rank Fusion (RRF) for best-of-both-worlds retrieval

The retriever is the critical bridge between the user's question and
the relevant document chunks that will be sent to the LLM.
"""

import time
from typing import Optional

from langchain_core.documents import Document

from app.config import RetrievalStrategy, Settings, get_settings
from app.rag.vectorstore import VectorStoreManager
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentRetriever:
    """
    Retrieves relevant document chunks for a given query.

    Supports multiple retrieval strategies and optional document-level
    filtering. All strategies return ranked results with relevance scores.
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        settings: Settings | None = None,
    ):
        self._vector_store = vector_store
        self._settings = settings or get_settings()

        # BM25 index for hybrid search (lazily built)
        self._bm25_index: Optional[object] = None
        self._bm25_corpus: list[Document] = []

    def retrieve(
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
        Retrieve the most relevant chunks for a query.

        Args:
            query: The user's question.
            top_k: Number of results to return. Defaults to config value.
            document_id: Restrict search to a specific document.
            strategy: Override the configured retrieval strategy.
            page_start: Only include chunks from this page onward.
            page_end: Only include chunks up to this page.
            source_filename: Filter by source filename (partial match).

        Returns:
            List of (Document, score) tuples, sorted by relevance.
            Score semantics depend on the strategy:
            - similarity/mmr: cosine similarity (higher = more relevant)
            - hybrid: RRF score (higher = more relevant)
        """
        top_k = top_k or self._settings.top_k
        strategy = strategy or self._settings.retrieval_strategy

        start_time = time.perf_counter()

        # Build metadata filter for document-level restriction
        search_kwargs: dict = {}
        chroma_filter = self._build_chroma_filter(
            document_id=document_id,
            page_start=page_start,
            page_end=page_end,
        )
        if chroma_filter:
            search_kwargs["filter"] = chroma_filter

        if strategy == RetrievalStrategy.SIMILARITY:
            results = self._similarity_search(query, top_k, search_kwargs)
        elif strategy == RetrievalStrategy.MMR:
            results = self._mmr_search(query, top_k, search_kwargs)
        elif strategy == RetrievalStrategy.HYBRID:
            results = self._hybrid_search(query, top_k, document_id)
        else:
            results = self._similarity_search(query, top_k, search_kwargs)

        # Post-retrieval filters (for things ChromaDB can't filter natively)
        if source_filename:
            results = [
                (doc, score) for doc, score in results
                if source_filename.lower() in doc.metadata.get("source", "").lower()
            ]

        elapsed = time.perf_counter() - start_time

        logger.info(
            "retrieval_complete",
            strategy=strategy.value,
            query_length=len(query),
            top_k=top_k,
            results_returned=len(results),
            document_filter=document_id,
            elapsed_seconds=round(elapsed, 3),
        )

        return results

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _similarity_search(
        self,
        query: str,
        top_k: int,
        search_kwargs: dict,
    ) -> list[tuple[Document, float]]:
        """
        Pure vector similarity search.

        Returns the top-K chunks closest to the query embedding
        by cosine similarity.
        """
        results = self._vector_store.store.similarity_search_with_relevance_scores(
            query=query,
            k=top_k,
            **search_kwargs,
        )
        return [(doc, max(0.0, min(1.0, score))) for doc, score in results]

    def _mmr_search(
        self,
        query: str,
        top_k: int,
        search_kwargs: dict,
    ) -> list[tuple[Document, float]]:
        """
        Maximal Marginal Relevance search.

        Balances relevance with diversity — useful when you want to
        avoid returning near-duplicate chunks from the same section.
        Fetches more candidates than needed, then re-ranks for diversity.
        """
        # Fetch extra candidates for MMR to select from
        fetch_k = min(top_k * 4, 50)
        lambda_mult = self._settings.mmr_lambda

        docs = self._vector_store.store.max_marginal_relevance_search(
            query=query,
            k=top_k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            **search_kwargs,
        )

        # MMR doesn't return scores natively, so we pair with 0.0
        # and let the ordering itself convey ranking
        return [(doc, 0.0) for doc in docs]

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        document_id: str | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Hybrid search combining BM25 keyword matching with vector similarity.

        Uses Reciprocal Rank Fusion (RRF) to merge the two ranked lists.
        BM25 catches exact keyword matches that embeddings might miss,
        while vector search captures semantic similarity.
        """
        from rank_bm25 import BM25Okapi

        # Get vector results
        search_kwargs: dict = {}
        if document_id:
            search_kwargs["filter"] = {"document_id": document_id}

        raw_vector_results = (
            self._vector_store.store.similarity_search_with_relevance_scores(
                query=query,
                k=top_k * 2,  # Fetch extra for fusion
                **search_kwargs,
            )
        )
        vector_results = [
            (doc, max(0.0, min(1.0, score))) for doc, score in raw_vector_results
        ]

        # Build BM25 index over the same corpus
        # We use all documents from the vector store for BM25
        try:
            all_docs_result = self._vector_store.store.get(
                include=["documents", "metadatas"],
                where={"document_id": document_id} if document_id else None,
            )
            all_docs = []
            documents_list = all_docs_result.get("documents", [])
            metadatas_list = all_docs_result.get("metadatas", [])
            ids_list = all_docs_result.get("ids", [])

            for i, (text, meta) in enumerate(
                zip(documents_list, metadatas_list)
            ):
                doc = Document(
                    page_content=text,
                    metadata=meta or {},
                )
                all_docs.append(doc)

            if not all_docs:
                return vector_results[:top_k]

            # Tokenize for BM25
            tokenized_corpus = [
                doc.page_content.lower().split() for doc in all_docs
            ]
            bm25 = BM25Okapi(tokenized_corpus)

            # Get BM25 scores
            tokenized_query = query.lower().split()
            bm25_scores = bm25.get_scores(tokenized_query)

            # Rank by BM25 score
            bm25_ranked = sorted(
                zip(all_docs, bm25_scores),
                key=lambda x: x[1],
                reverse=True,
            )[: top_k * 2]

        except Exception as e:
            logger.warning(
                "bm25_search_failed_falling_back_to_vector",
                error=str(e),
            )
            return vector_results[:top_k]

        # Reciprocal Rank Fusion
        rrf_scores: dict[str, tuple[Document, float]] = {}
        k_param = 60  # RRF constant

        # Score vector results
        for rank, (doc, _score) in enumerate(vector_results):
            doc_key = self._doc_key(doc)
            rrf = 1.0 / (k_param + rank + 1)
            if doc_key in rrf_scores:
                existing_doc, existing_score = rrf_scores[doc_key]
                rrf_scores[doc_key] = (existing_doc, existing_score + rrf)
            else:
                rrf_scores[doc_key] = (doc, rrf)

        # Score BM25 results
        for rank, (doc, _score) in enumerate(bm25_ranked):
            doc_key = self._doc_key(doc)
            rrf = 1.0 / (k_param + rank + 1)
            if doc_key in rrf_scores:
                existing_doc, existing_score = rrf_scores[doc_key]
                rrf_scores[doc_key] = (existing_doc, existing_score + rrf)
            else:
                rrf_scores[doc_key] = (doc, rrf)

        # Sort by fused score and return top-K
        fused = sorted(
            rrf_scores.values(),
            key=lambda x: x[1],
            reverse=True,
        )

        return fused[:top_k]

    @staticmethod
    def _build_chroma_filter(
        document_id: str | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> dict | None:
        """
        Build a ChromaDB where-filter from the provided constraints.

        ChromaDB uses a MongoDB-like filter syntax:
        {"$and": [{"field": {"$gte": val}}, ...]}
        """
        conditions = []

        if document_id:
            conditions.append({"document_id": document_id})
        if page_start is not None:
            conditions.append({"page": {"$gte": page_start}})
        if page_end is not None:
            conditions.append({"page": {"$lte": page_end}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    @staticmethod
    def _doc_key(doc: Document) -> str:
        """
        Create a unique key for a document chunk.

        Used for deduplication during rank fusion.
        """
        meta = doc.metadata
        return (
            f"{meta.get('document_id', '')}_"
            f"{meta.get('page', '')}_"
            f"{meta.get('chunk_index', '')}"
        )
