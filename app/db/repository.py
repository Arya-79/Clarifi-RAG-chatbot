"""
Repository layer — all database queries live here.

The Repository pattern keeps SQL out of services and routes. Business
logic asks for "the last 10 messages in this session"; it never knows
whether that came from Postgres, SQLite, or a cache.

Why this matters beyond tidiness:
- Query optimisation happens in one place. When a query gets slow, you
  fix it here without touching business logic.
- Swapping the storage backend touches one file.
- Queries are trivially unit-testable in isolation.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.models import ChatMessage, ChatSession, Document
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentRepository:
    """Queries against the `documents` table."""

    def __init__(self, db: Session):
        self._db = db

    def get(self, document_id: str) -> Document | None:
        """Fetch a single document by its content hash."""
        return self._db.get(Document, document_id)

    def exists(self, document_id: str) -> bool:
        """
        Check existence without loading the row.

        Uses SELECT 1 ... LIMIT 1 rather than fetching the full record —
        meaningfully cheaper when all you need is a boolean.
        """
        stmt = select(select(Document.id).where(Document.id == document_id).exists())
        return bool(self._db.scalar(stmt))

    def list_all(self, limit: int = 100, offset: int = 0) -> list[Document]:
        """
        List indexed documents, newest first.

        Paginated by default — an unbounded SELECT * is a production
        incident waiting to happen once the table grows.
        """
        stmt = (
            select(Document)
            .order_by(Document.indexed_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self._db.scalars(stmt).all())

    def count(self) -> int:
        """Total number of indexed documents."""
        return self._db.scalar(select(func.count()).select_from(Document)) or 0

    def upsert(
        self,
        document_id: str,
        filename: str,
        page_count: int,
        chunk_count: int,
        file_size_bytes: int,
        storage_uri: str | None = None,
    ) -> Document:
        """
        Insert a document, or update it if the ID already exists.

        Uses PostgreSQL's INSERT ... ON CONFLICT DO UPDATE so the whole
        thing is one atomic statement. The naive SELECT-then-INSERT
        alternative has a race condition: two concurrent uploads of the
        same file can both see "not found" and both try to INSERT.

        Falls back to a merge() for non-Postgres backends (SQLite in dev).
        """
        dialect = self._db.bind.dialect.name if self._db.bind else ""

        if dialect == "postgresql":
            stmt = (
                pg_insert(Document)
                .values(
                    id=document_id,
                    filename=filename,
                    page_count=page_count,
                    chunk_count=chunk_count,
                    file_size_bytes=file_size_bytes,
                    storage_uri=storage_uri,
                )
                .on_conflict_do_update(
                    index_elements=[Document.id],
                    set_={
                        "filename": filename,
                        "page_count": page_count,
                        "chunk_count": chunk_count,
                        "file_size_bytes": file_size_bytes,
                        "storage_uri": storage_uri,
                    },
                )
                .returning(Document)
            )
            document = self._db.scalar(stmt)
        else:
            document = self._db.merge(
                Document(
                    id=document_id,
                    filename=filename,
                    page_count=page_count,
                    chunk_count=chunk_count,
                    file_size_bytes=file_size_bytes,
                    storage_uri=storage_uri,
                )
            )

        self._db.flush()
        logger.info("document_upserted", document_id=document_id, filename=filename)
        return document

    def delete(self, document_id: str) -> bool:
        """Delete a document. Returns True if a row was removed."""
        result = self._db.execute(delete(Document).where(Document.id == document_id))
        deleted = result.rowcount > 0
        if deleted:
            logger.info("document_deleted", document_id=document_id)
        return deleted


class ChatRepository:
    """Queries against `chat_sessions` and `chat_messages`."""

    def __init__(self, db: Session):
        self._db = db

    # -- sessions ------------------------------------------------------

    def create_session(self, document_id: str | None = None) -> str:
        """Create a new conversation and return its ID."""
        session_id = str(uuid.uuid4())
        self._db.add(ChatSession(id=session_id, document_id=document_id))
        self._db.flush()
        logger.info("session_created", session_id=session_id)
        return session_id

    def session_exists(self, session_id: str) -> bool:
        """Check whether a session exists, without loading it."""
        stmt = select(
            select(ChatSession.id).where(ChatSession.id == session_id).exists()
        )
        return bool(self._db.scalar(stmt))

    def touch_session(self, session_id: str) -> None:
        """Bump last_active_at so idle-session cleanup can find stale rows."""
        session = self._db.get(ChatSession, session_id)
        if session is not None:
            session.last_active_at = datetime.now(timezone.utc)

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all its messages.

        Messages go with it via ON DELETE CASCADE — one statement
        instead of a two-step delete.
        """
        result = self._db.execute(
            delete(ChatSession).where(ChatSession.id == session_id)
        )
        return result.rowcount > 0

    def list_sessions(self, limit: int = 50) -> list[dict]:
        """
        List sessions with their message counts, most recently active first.

        Uses a GROUP BY aggregate instead of loading every session and
        counting its messages in Python — one query rather than N+1.
        """
        stmt = (
            select(
                ChatSession.id,
                ChatSession.created_at,
                ChatSession.last_active_at,
                func.count(ChatMessage.id).label("message_count"),
            )
            .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.id)
            .group_by(ChatSession.id)
            .order_by(ChatSession.last_active_at.desc())
            .limit(limit)
        )
        return [
            {
                "session_id": row.id,
                "created_at": row.created_at,
                "last_active_at": row.last_active_at,
                "message_count": row.message_count,
                "turn_count": row.message_count // 2,
            }
            for row in self._db.execute(stmt)
        ]

    # -- messages ------------------------------------------------------

    def add_exchange(self, session_id: str, question: str, answer: str) -> None:
        """Persist one question/answer pair."""
        self._db.add_all(
            [
                ChatMessage(session_id=session_id, role="human", content=question),
                ChatMessage(session_id=session_id, role="ai", content=answer),
            ]
        )
        self.touch_session(session_id)
        self._db.flush()

    def get_recent_messages(
        self, session_id: str, limit: int
    ) -> list[tuple[str, str]]:
        """
        Return the last `limit` messages as (role, content), oldest first.

        The pruning happens in SQL via ORDER BY created_at DESC LIMIT n,
        not by loading the whole conversation into Python and slicing.
        For a long conversation that's the difference between reading
        2000 rows and reading 20.

        The result is reversed in Python so callers get chronological
        order, which is what the LLM needs.
        """
        stmt = (
            select(ChatMessage.role, ChatMessage.content)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(limit)
        )
        rows = list(self._db.execute(stmt))
        rows.reverse()
        return [(row.role, row.content) for row in rows]

    def clear_messages(self, session_id: str) -> int:
        """Delete all messages in a session, keeping the session itself."""
        result = self._db.execute(
            delete(ChatMessage).where(ChatMessage.session_id == session_id)
        )
        return result.rowcount
