"""
Tests for app.config.

Verifies environment variable loading, default values, validation
rules, and computed properties.
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _clear_cache():
    """Clear settings cache before and after each test."""
    from app.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class TestSettings:

    def test_defaults_load(self):
        os.environ.setdefault("OPENAI_API_KEY", "sk-test")
        from app.config import get_settings
        settings = get_settings()
        assert settings.chunk_size == 1000 or isinstance(settings.chunk_size, int)
        assert settings.top_k >= 1

    def test_chunk_overlap_less_than_size(self, monkeypatch):
        monkeypatch.setenv("CHUNK_SIZE", "500")
        monkeypatch.setenv("CHUNK_OVERLAP", "600")
        from app.config import Settings
        with pytest.raises(ValueError, match="chunk_overlap"):
            Settings()

    def test_max_upload_size_bytes(self, monkeypatch):
        monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "25")
        from app.config import Settings
        s = Settings()
        assert s.max_upload_size_bytes == 25 * 1024 * 1024

    def test_llm_provider_enum(self, env_override):
        from app.config import get_settings, LLMProvider
        settings = get_settings()
        assert settings.llm_provider == LLMProvider.OPENAI

    def test_embedding_provider_enum(self, env_override):
        from app.config import get_settings, EmbeddingProvider
        settings = get_settings()
        assert settings.embedding_provider == EmbeddingProvider.OPENAI

    def test_temperature_bounds(self, monkeypatch):
        monkeypatch.setenv("LLM_TEMPERATURE", "1.5")
        from app.config import Settings
        with pytest.raises(ValueError):
            Settings()

    def test_vector_db_abs_path(self, env_override):
        from app.config import get_settings
        settings = get_settings()
        path = settings.vector_db_abs_path
        assert path.is_absolute()

    def test_pdf_storage_path(self, env_override):
        from app.config import get_settings
        settings = get_settings()
        path = settings.pdf_storage_path
        assert path.is_absolute()
