"""
Database engine and session management.

Creates a single SQLAlchemy engine for the process and provides
context-managed sessions for callers.

Design decisions:
- Connection pooling (QueuePool) is configured explicitly. Without a
  pool, every query opens a fresh TCP connection to Postgres — that
  handshake dominates latency for short queries.
- `pool_pre_ping=True` issues a cheap SELECT 1 before handing out a
  connection. This is what prevents the classic "server closed the
  connection unexpectedly" error after an idle period (RDS closes
  idle connections; the pool doesn't know until it tries to use one).
- SQLite fallback: if DATABASE_URL points at SQLite, the pooling args
  are dropped since SQLite doesn't support them. This lets the app run
  locally with zero infrastructure while using Postgres in production.
- Sessions are handed out via a contextmanager that commits on success
  and rolls back on exception — callers can never leak a transaction.
"""

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.models import Base
from app.utils.logger import get_logger

logger = get_logger(__name__)

_engine: Engine | None = None
_SessionFactory: sessionmaker[Session] | None = None


def _build_engine() -> Engine:
    """Create the SQLAlchemy engine from configuration."""
    settings = get_settings()
    url = settings.database_url

    if url.startswith("sqlite"):
        # SQLite doesn't support connection pooling options, and needs
        # check_same_thread=False because FastAPI runs handlers across
        # a thread pool.
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            echo=settings.db_echo,
            future=True,
        )

        # SQLite disables foreign-key enforcement by default, so ON DELETE
        # CASCADE silently no-ops (e.g. deleting a chat session would orphan
        # its messages). Turn it on for every new connection. Postgres enforces
        # FKs natively, so this listener is SQLite-only.
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        logger.info("db_engine_created", backend="sqlite", url=url)
        return engine

    engine = create_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
        pool_recycle=settings.db_pool_recycle,
        pool_pre_ping=True,
        echo=settings.db_echo,
        future=True,
    )
    logger.info(
        "db_engine_created",
        backend="postgresql",
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )
    return engine


def get_engine() -> Engine:
    """Return the process-wide SQLAlchemy engine, creating it on first use."""
    global _engine
    if _engine is None:
        _engine = _build_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide session factory."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            expire_on_commit=False,
            future=True,
        )
    return _SessionFactory


@contextmanager
def session_scope() -> Iterator[Session]:
    """
    Provide a transactional scope around a series of operations.

    Commits on clean exit, rolls back on any exception, and always
    closes the session so the connection returns to the pool.

    Usage:
        with session_scope() as db:
            db.add(obj)
    """
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """
    FastAPI dependency that yields a database session per request.

    Usage:
        @router.get("/things")
        def list_things(db: Session = Depends(get_db)):
            ...
    """
    with session_scope() as session:
        yield session


def init_db() -> None:
    """
    Create all tables if they don't exist.

    In production, Alembic migrations are the source of truth and this
    is a no-op safety net for fresh environments and local development.
    """
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("db_schema_ready", tables=list(Base.metadata.tables.keys()))


def dispose_engine() -> None:
    """Close all pooled connections. Called on application shutdown."""
    global _engine, _SessionFactory
    if _engine is not None:
        _engine.dispose()
        logger.info("db_engine_disposed")
    _engine = None
    _SessionFactory = None
