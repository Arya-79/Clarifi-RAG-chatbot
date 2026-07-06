"""
Centralized application configuration using Pydantic Settings.

All configuration is loaded from environment variables (or .env file).
Provides typed, validated access to every setting the application needs.
"""

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    OPENAI = "openai"
    GOOGLE = "google"
    OLLAMA = "ollama"


class EmbeddingProvider(str, Enum):
    OPENAI = "openai"
    GOOGLE = "google"
    SENTENCE_TRANSFORMERS = "sentence-transformers"


class RetrievalStrategy(str, Enum):
    SIMILARITY = "similarity"
    MMR = "mmr"
    HYBRID = "hybrid"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- API Keys ---
    openai_api_key: Optional[str] = Field(default=None)
    google_api_key: Optional[str] = Field(default=None)

    # --- LLM ---
    llm_provider: LLMProvider = Field(default=LLMProvider.OPENAI)
    model_name: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    # Base URL for a locally running Ollama server. Only used when
    # llm_provider is 'ollama', which needs no API key at all.
    ollama_base_url: str = Field(default="http://localhost:11434")

    # --- Embeddings ---
    embedding_provider: EmbeddingProvider = Field(default=EmbeddingProvider.OPENAI)
    embedding_model: str = Field(default="text-embedding-3-small")

    # --- RAG ---
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=200, ge=0, le=5000)
    top_k: int = Field(default=8, ge=1, le=50)
    retrieval_strategy: RetrievalStrategy = Field(
        default=RetrievalStrategy.SIMILARITY
    )
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- Reranking ---
    enable_reranking: bool = Field(default=False)
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    rerank_top_k: int = Field(default=3, ge=1, le=50)

    # --- Security ---
    api_key: Optional[str] = Field(
        default=None,
        description="Optional API key for endpoint authentication.",
    )
    rate_limit_rpm: int = Field(
        default=60,
        ge=1,
        le=10000,
        description="Maximum requests per minute per client.",
    )

    # --- Vector DB ---
    vector_db_path: str = Field(default="./data/chroma_db")

    # --- Relational DB (metadata, sessions, chat history) ---
    database_url: str = Field(
        default="sqlite:///./data/app.db",
        description=(
            "SQLAlchemy connection URL. Postgres in production "
            "(postgresql+psycopg://user:pass@host:5432/db), SQLite locally "
            "so the app runs with zero infrastructure."
        ),
    )
    db_pool_size: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Persistent connections kept open in the pool.",
    )
    db_max_overflow: int = Field(
        default=10,
        ge=0,
        le=100,
        description="Extra connections allowed above pool_size under load.",
    )
    db_pool_timeout: int = Field(
        default=30,
        ge=1,
        description="Seconds to wait for a free connection before erroring.",
    )
    db_pool_recycle: int = Field(
        default=1800,
        ge=60,
        description=(
            "Recycle connections older than this many seconds. Prevents "
            "using connections that a proxy or RDS has silently closed."
        ),
    )
    db_echo: bool = Field(
        default=False,
        description="Log every SQL statement. Useful in dev, noisy in prod.",
    )

    # --- AWS ---
    aws_region: str = Field(default="ap-south-1")
    s3_bucket: Optional[str] = Field(
        default=None,
        description=(
            "S3 bucket for PDF storage. If unset, PDFs are stored on the "
            "local filesystem instead."
        ),
    )
    aws_access_key_id: Optional[str] = Field(default=None)
    aws_secret_access_key: Optional[str] = Field(default=None)

    # --- Application ---
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)
    log_level: str = Field(default="INFO")
    max_history_turns: int = Field(default=10, ge=1, le=100)

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_less_than_chunk(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if v >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({v}) must be less than chunk_size ({chunk_size})"
            )
        return v

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def use_s3(self) -> bool:
        """True when PDFs should be stored in S3 rather than on local disk."""
        return bool(self.s3_bucket)

    @property
    def is_postgres(self) -> bool:
        """True when the relational store is PostgreSQL."""
        return self.database_url.startswith(("postgresql", "postgres"))

    @property
    def vector_db_abs_path(self) -> Path:
        return Path(self.vector_db_path).resolve()

    @property
    def pdf_storage_path(self) -> Path:
        return Path("./data/pdfs").resolve()


@lru_cache()
def get_settings() -> Settings:
    """
    Return a cached Settings instance.

    Using lru_cache ensures the .env file is read only once and the same
    Settings object is reused throughout the application lifetime.
    """
    return Settings()
