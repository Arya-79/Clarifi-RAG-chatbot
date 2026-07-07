"""
Embedding model factory.

Creates the appropriate LangChain embedding model based on configuration.
Supports OpenAI, Google, and SentenceTransformers (local) providers.

The factory pattern lets the rest of the codebase work with a single
Embeddings interface regardless of which provider is configured.
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import EmbeddingProvider, Settings, get_settings
from app.utils.exceptions import ConfigurationError, EmbeddingError
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _create_openai_embeddings(settings: Settings) -> Embeddings:
    """Create OpenAI embedding model."""
    if not settings.openai_api_key:
        raise ConfigurationError(
            "OPENAI_API_KEY is required when embedding_provider is 'openai'."
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )


def _create_google_embeddings(settings: Settings) -> Embeddings:
    """Create Google Generative AI embedding model."""
    if not settings.google_api_key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is required when embedding_provider is 'google'."
        )
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )


def _create_sentence_transformer_embeddings(settings: Settings) -> Embeddings:
    """Create local SentenceTransformers embedding model."""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )


# Registry mapping provider enum to factory function
_FACTORY_MAP = {
    EmbeddingProvider.OPENAI: _create_openai_embeddings,
    EmbeddingProvider.GOOGLE: _create_google_embeddings,
    EmbeddingProvider.SENTENCE_TRANSFORMERS: _create_sentence_transformer_embeddings,
}


@lru_cache()
def get_embedding_model() -> Embeddings:
    """
    Return a cached embedding model instance based on configuration.

    The model is created once and reused for the application's lifetime.
    This avoids re-loading local models or re-initializing API clients
    on every request.

    Returns:
        A LangChain Embeddings instance.

    Raises:
        ConfigurationError: If the provider is unknown or API key is missing.
        EmbeddingError: If the model fails to initialize.
    """
    settings = get_settings()
    provider = settings.embedding_provider

    factory = _FACTORY_MAP.get(provider)
    if factory is None:
        raise ConfigurationError(
            f"Unknown embedding provider: '{provider.value}'. "
            f"Supported: {[p.value for p in EmbeddingProvider]}"
        )

    try:
        model = factory(settings)
        logger.info(
            "embedding_model_initialized",
            provider=provider.value,
            model=settings.embedding_model,
        )
        return model
    except ConfigurationError:
        raise
    except Exception as e:
        logger.error(
            "embedding_model_init_failed",
            provider=provider.value,
            model=settings.embedding_model,
            error=str(e),
        )
        raise EmbeddingError(
            f"Failed to initialize {provider.value} embeddings: {e}"
        ) from e
