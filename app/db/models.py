"""
SQLAlchemy ORM models.

Defines the relational schema backing the application:

    documents          — one row per indexed PDF
    chat_sessions      — one row per conversation
    chat_messages      — one row per message (human or AI turn)

Design decisions:
- UUID/hash string primary keys so IDs are stable across environments
  and can be generated client-side without a DB round-trip.
- ON DELETE CASCADE from sessions to messages so deleting a
  conversation cleans up its messages in a single statement.
- Composite index on (session_id, created_at) because the hottest
  query in the app is "fetch the last N messages for this session
  in chronological order".
- Timestamps are timezone-aware and set server-side via func.now()
  so all rows agree on a clock even across multiple app instances.
"""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Document(Base):
    """
    An indexed PDF document.

    The primary key is the SHA-256 hash of the file contents, which
    gives us free deduplication: uploading the same PDF twice produces
    the same ID and the INSERT is skipped.
    """

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    # Where the original PDF lives. Local path in dev, s3:// URI in AWS.
    storage_uri: Mapped[str | None] = mapped_column(String(512), nullable=True)

    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id[:8]}… filename={self.filename!r}>"


class ChatSession(Base):
    """
    A single conversation thread.

    Sessions are created lazily on the first question and are what
    make follow-up questions ("tell me more about that") work.
    """

    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)

    # Optional filter: if set, this conversation is scoped to one document.
    document_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_active_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.created_at",
    )

    def __repr__(self) -> str:
        return f"<ChatSession id={self.id[:8]}…>"


class ChatMessage(Base):
    """
    One turn in a conversation.

    `role` is either 'human' or 'ai', mirroring LangChain's
    HumanMessage / AIMessage split so conversion is trivial.
    """

    __tablename__ = "chat_messages"

    # BIGINT on Postgres (production), but SQLite only auto-generates a PK
    # when the column is exactly INTEGER PRIMARY KEY (a rowid alias), so use a
    # dialect variant to keep dev/test on SQLite working.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    session: Mapped["ChatSession"] = relationship(back_populates="messages")

    # The hottest query in the app: last N messages for a session,
    # chronologically. A composite index turns this from a scan into a seek.
    __table_args__ = (
        Index("ix_chat_messages_session_created", "session_id", "created_at"),
    )

    def __repr__(self) -> str:
        preview = self.content[:30].replace("\n", " ")
        return f"<ChatMessage role={self.role} content={preview!r}…>"
