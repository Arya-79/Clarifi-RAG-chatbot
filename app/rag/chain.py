"""
RAG chain — the core question-answering pipeline.

Orchestrates the full flow:
1. Contextualize the question using chat history
2. Retrieve relevant chunks from the vector store
3. Format context with page numbers
4. Send context + question to the LLM
5. Parse and return the answer with source citations

This module builds a LangChain chain but keeps explicit control
over each step (rather than using create_retrieval_chain) so we
can extract source metadata and handle errors at each stage.
"""

import time
from dataclasses import dataclass, field
from typing import AsyncIterator

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from app.api.schemas import ChatResponse, SourceChunk
from app.config import get_settings
from app.rag.history import ChatHistoryManager, get_history_manager
from app.rag.llm import get_llm
from app.rag.prompts import CONTEXTUALIZE_PROMPT, QA_PROMPT
from app.rag.reranker import CrossEncoderReranker, RerankerFactory
from app.services.vectorstore_service import VectorStoreService, get_vectorstore_service
from app.utils.exceptions import LLMError
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RAGResult:
    """Internal result object from the RAG pipeline."""

    answer: str
    sources: list[SourceChunk] = field(default_factory=list)
    contextualized_query: str = ""
    elapsed_seconds: float = 0.0


class RAGChain:
    """
    The main RAG pipeline.

    Manages the full cycle from user question to grounded answer.
    Stateless per-call — conversation state lives in ChatHistoryManager.
    """

    def __init__(
        self,
        vectorstore_service: VectorStoreService | None = None,
        history_manager: ChatHistoryManager | None = None,
    ):
        self._vs_service = vectorstore_service or get_vectorstore_service()
        self._history = history_manager or get_history_manager()
        self._llm = get_llm()
        self._output_parser = StrOutputParser()
        self._settings = get_settings()

        # Cross-encoder reranker (None if disabled)
        self._reranker: CrossEncoderReranker | None = None
        if self._settings.enable_reranking:
            try:
                from app.rag.reranker import RerankerBackend
                self._reranker = RerankerFactory.get_reranker(
                    RerankerBackend.CROSS_ENCODER
                )
                logger.info("reranker_enabled", model=self._settings.reranker_model)
            except Exception as e:
                logger.warning("reranker_init_failed", error=str(e))

        # Build the contextualizer chain
        self._contextualize_chain = (
            CONTEXTUALIZE_PROMPT | self._llm | self._output_parser
        )

    async def answer(
        self,
        question: str,
        session_id: str | None = None,
        document_id: str | None = None,
        top_k: int | None = None,
        strategy: str | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        source_filename: str | None = None,
    ) -> tuple[ChatResponse, str]:
        """
        Process a user question through the full RAG pipeline.

        Args:
            question: The user's question.
            session_id: Optional session ID for conversation continuity.
            document_id: Optional document filter.
            top_k: Override number of chunks to retrieve.
            strategy: Override retrieval strategy.
            page_start: Filter chunks from this page onward.
            page_end: Filter chunks up to this page.
            source_filename: Filter by source filename.

        Returns:
            Tuple of (ChatResponse, session_id).
        """
        start_time = time.perf_counter()
        settings = get_settings()

        # Parse strategy override
        from app.config import RetrievalStrategy
        strategy_enum = None
        if strategy:
            try:
                strategy_enum = RetrievalStrategy(strategy)
            except ValueError:
                pass

        # Step 1: Manage session
        session_id = self._history.get_or_create_session(session_id)
        chat_history = self._history.get_history(session_id)

        logger.info(
            "rag_pipeline_start",
            session_id=session_id,
            question_length=len(question),
            history_turns=len(chat_history) // 2,
            document_filter=document_id,
        )

        # Step 2: Contextualize the question if there's history
        contextualized_query = await self._contextualize_question(
            question, chat_history
        )

        # Step 3: Retrieve relevant chunks
        retrieval_start = time.perf_counter()
        results = self._vs_service.search(
            query=contextualized_query,
            document_id=document_id,
            top_k=top_k,
            strategy=strategy_enum,
            page_start=page_start,
            page_end=page_end,
            source_filename=source_filename,
        )
        retrieval_time = time.perf_counter() - retrieval_start

        logger.info(
            "retrieval_done",
            session_id=session_id,
            chunks_retrieved=len(results),
            retrieval_seconds=round(retrieval_time, 3),
        )

        # Step 3b: Rerank if enabled
        if self._reranker and results:
            rerank_start = time.perf_counter()
            results = self._reranker.rerank(
                query=contextualized_query,
                documents=results,
                top_k=self._settings.rerank_top_k,
            )
            rerank_time = time.perf_counter() - rerank_start
            logger.info(
                "reranking_done",
                session_id=session_id,
                reranked_count=len(results),
                rerank_seconds=round(rerank_time, 3),
            )

        # Step 4: Build context string with page references
        context_str, sources = self._format_context(results)

        # Step 5: Generate answer
        inference_start = time.perf_counter()
        try:
            answer = await self._generate_answer(
                question=question,
                context=context_str,
                chat_history=chat_history,
            )
        except Exception as e:
            logger.error(
                "llm_inference_failed",
                session_id=session_id,
                error=str(e),
            )
            raise LLMError(f"LLM inference failed: {e}") from e

        inference_time = time.perf_counter() - inference_start
        total_time = time.perf_counter() - start_time

        # Step 6: Record exchange in history
        self._history.add_exchange(session_id, question, answer)

        logger.info(
            "rag_pipeline_complete",
            session_id=session_id,
            answer_length=len(answer),
            sources_count=len(sources),
            retrieval_seconds=round(retrieval_time, 3),
            inference_seconds=round(inference_time, 3),
            total_seconds=round(total_time, 3),
        )

        response = ChatResponse(
            answer=answer,
            sources=sources,
            session_id=session_id,
        )

        return response, session_id

    async def stream_answer(
        self,
        question: str,
        session_id: str | None = None,
        document_id: str | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream the RAG answer token-by-token via Server-Sent Events.

        Yields JSON-encoded chunks. The first chunk contains source
        metadata; subsequent chunks contain answer tokens; the final
        chunk signals completion.

        Args:
            question: The user's question.
            session_id: Optional session ID.
            document_id: Optional document filter.

        Yields:
            JSON strings for SSE consumption.
        """
        import json

        settings = get_settings()

        # Everything before the first token is wrapped, because once SSE
        # headers are on the wire an exception can no longer become an
        # HTTP error response — the connection would just drop and the
        # client would see a truncated stream with no explanation.
        try:
            # Manage session
            session_id = self._history.get_or_create_session(session_id)
            chat_history = self._history.get_history(session_id)

            # Contextualize
            contextualized_query = await self._contextualize_question(
                question, chat_history
            )

            # Retrieve
            results = self._vs_service.search(
                query=contextualized_query,
                document_id=document_id,
            )

            # Rerank if enabled
            if self._reranker and results:
                results = self._reranker.rerank(
                    query=contextualized_query,
                    documents=results,
                    top_k=self._settings.rerank_top_k,
                )

            context_str, sources = self._format_context(results)

            prompt_messages = await QA_PROMPT.ainvoke({
                "context": context_str,
                "chat_history": chat_history,
                "input": question,
            })
        except Exception as e:
            logger.error("stream_setup_failed", error=str(e), exc_info=True)
            yield json.dumps({"type": "error", "detail": str(e)})
            return

        # Emit sources first
        yield json.dumps({
            "type": "sources",
            "session_id": session_id,
            "sources": [s.model_dump() for s in sources],
        })

        # Stream answer tokens
        full_answer_parts: list[str] = []

        try:
            async for chunk in self._llm.astream(prompt_messages):
                token = chunk.content
                if token:
                    full_answer_parts.append(token)
                    yield json.dumps({
                        "type": "token",
                        "content": token,
                    })
        except Exception as e:
            logger.error("stream_generation_failed", error=str(e), exc_info=True)
            yield json.dumps({
                "type": "error",
                "detail": str(e),
            })
            return

        # Record in history. A failure to persist must not destroy an
        # answer the user already received — log it and still close the
        # stream cleanly, otherwise the connection drops and the client
        # sees a truncated response with no explanation.
        full_answer = "".join(full_answer_parts)
        try:
            self._history.add_exchange(session_id, question, full_answer)
        except Exception as e:
            logger.error("history_persist_failed", error=str(e), exc_info=True)

        # Final completion signal
        yield json.dumps({
            "type": "done",
            "session_id": session_id,
        })

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _contextualize_question(
        self,
        question: str,
        chat_history: list[BaseMessage],
    ) -> str:
        """
        Rewrite a follow-up question into a standalone query.

        If there's no chat history, the question is already standalone
        and is returned as-is (saving an LLM call).
        """
        if not chat_history:
            return question

        try:
            contextualized = await self._contextualize_chain.ainvoke({
                "chat_history": chat_history,
                "input": question,
            })
            logger.debug(
                "question_contextualized",
                original=question,
                contextualized=contextualized,
            )
            return contextualized
        except Exception as e:
            logger.warning(
                "contextualization_failed_using_original",
                error=str(e),
            )
            return question

    async def _generate_answer(
        self,
        question: str,
        context: str,
        chat_history: list[BaseMessage],
    ) -> str:
        """
        Generate an answer using the QA prompt, context, and history.
        """
        chain = QA_PROMPT | self._llm | self._output_parser

        answer = await chain.ainvoke({
            "context": context,
            "chat_history": chat_history,
            "input": question,
        })

        return answer.strip()

    @staticmethod
    def _format_context(
        results: list[tuple],
    ) -> tuple[str, list[SourceChunk]]:
        """
        Format retrieved chunks into a context string and source list.

        The context string includes page markers so the LLM can
        reference specific pages in its answer. The source list
        is returned separately for the API response.
        """
        if not results:
            return "No relevant context found.", []

        context_parts: list[str] = []
        sources: list[SourceChunk] = []
        seen_pages: set[tuple[str, int]] = set()

        for doc, score in results:
            page = doc.metadata.get("page", 0)
            doc_id = doc.metadata.get("document_id", "")
            content = doc.page_content.strip()

            # Add to context with page marker
            context_parts.append(
                f"[Source: Page {page}]\n{content}"
            )

            # Deduplicate sources by (document_id, page)
            key = (doc_id, page)
            if key not in seen_pages:
                seen_pages.add(key)
                sources.append(SourceChunk(
                    page=page,
                    content=content[:500],  # Truncate for response size
                    score=round(score, 4) if score else None,
                ))

        context_str = "\n\n---\n\n".join(context_parts)
        return context_str, sources


# ---------------------------------------------------------------------------
# Singleton access
# ---------------------------------------------------------------------------

_rag_chain: RAGChain | None = None


def get_rag_chain() -> RAGChain:
    """Return the singleton RAGChain instance."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain
