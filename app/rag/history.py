"""
Conversation history manager — database-backed.

Persists chat history to the relational store (PostgreSQL in production,
SQLite in local development) instead of holding it in process memory.

Why this changed from an in-memory dict:
- Restarting the server no longer wipes every conversation.
- Multiple app instances behind a load balancer share the same history,
  so a follow-up question routed to a different container still works.
  An in-memory dict silently breaks the moment you scale past one replica.
- Pruning happens in SQL (ORDER BY ... LIMIT n) rather than by loading
  the full conversation into Python and slicing it.

The public interface is deliberately unchanged from the in-memory
version, so RAGChain and the API routes did not need to be touched.
"""

import threading

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.config import get_settings
from app.db.repository import ChatRepository
from app.db.session import session_scope
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ChatHistoryManager:
    """
    Manages conversation histories, persisted to the database.

    Each session holds an ordered list of human/AI message pairs.
    Only the most recent `max_turns` turns are loaded into the LLM
    context; older messages remain in the database for audit and
    analytics but are not replayed to the model.
    """

    def __init__(self):
        self._settings = get_settings()

    @property
    def max_turns(self) -> int:
        return self._settings.max_history_turns

    def create_session(self, document_id: str | None = None) -> str:
        """Create a new chat session and return its ID."""
        with session_scope() as db:
            return ChatRepository(db).create_session(document_id=document_id)

    def get_or_create_session(self, session_id: str | None) -> str:
        """
        Return the session ID, creating a new session if needed.

        A new session is created when no ID is supplied, or when the
        supplied ID is unknown (for example a stale ID from a browser
        tab left open across a database reset).
        """
        with session_scope() as db:
            repo = ChatRepository(db)
            if session_id and repo.session_exists(session_id):
                return session_id
            return repo.create_session()

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """
        Return recent history for a session as LangChain message objects.

        Capped at `max_turns * 2` messages. The cap is applied in the
        SQL query, not after loading, so conversation length does not
        affect query cost.
        """
        limit = self.max_turns * 2
        with session_scope() as db:
            rows = ChatRepository(db).get_recent_messages(session_id, limit=limit)

        return [
            HumanMessage(content=content)
            if role == "human"
            else AIMessage(content=content)
            for role, content in rows
        ]

    def add_exchange(self, session_id: str, question: str, answer: str) -> None:
        """
        Record a question/answer pair.

        Both messages are written inside a single transaction, so a
        crash mid-write can never leave a question stored without its
        answer.
        """
        with session_scope() as db:
            ChatRepository(db).add_exchange(session_id, question, answer)

    def clear_session(self, session_id: str) -> None:
        """Delete all messages in a session, keeping the session itself."""
        with session_scope() as db:
            removed = ChatRepository(db).clear_messages(session_id)
        logger.info("session_cleared", session_id=session_id, removed=removed)

    def delete_session(self, session_id: str) -> None:
        """Delete a session and, by cascade, all of its messages."""
        with session_scope() as db:
            ChatRepository(db).delete_session(session_id)
        logger.info("session_deleted", session_id=session_id)

    def get_active_sessions(self) -> list[dict]:
        """Return summary info for recent sessions."""
        with session_scope() as db:
            return ChatRepository(db).list_sessions()


# Module-level singleton — shared across the application
_history_manager: ChatHistoryManager | None = None
_init_lock = threading.Lock()


def get_history_manager() -> ChatHistoryManager:
    """
    Return the singleton ChatHistoryManager instance.

    Double-checked locking: the fast path avoids acquiring the lock
    once the instance exists, while the lock still prevents two threads
    from constructing it simultaneously during startup.
    """
    global _history_manager
    if _history_manager is None:
        with _init_lock:
            if _history_manager is None:
                _history_manager = ChatHistoryManager()
    return _history_manager
