"""
LLM model factory.

Creates the appropriate LangChain chat model based on configuration.
Supports OpenAI (GPT-4o, GPT-4, GPT-3.5), Google (Gemini), and Ollama
(local models, no API key required).

Like the embedding factory, this uses a registry pattern so the rest
of the application works against a single BaseChatModel interface.
"""

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from app.config import LLMProvider, Settings, get_settings
from app.utils.exceptions import ConfigurationError, LLMError
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _create_openai_llm(settings: Settings) -> BaseChatModel:
    """Create an OpenAI chat model."""
    if not settings.openai_api_key:
        raise ConfigurationError(
            "OPENAI_API_KEY is required when llm_provider is 'openai'."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.model_name,
        temperature=settings.llm_temperature,
        openai_api_key=settings.openai_api_key,
        streaming=True,  # Enable streaming for SSE support
    )


def _create_google_llm(settings: Settings) -> BaseChatModel:
    """Create a Google Generative AI chat model."""
    if not settings.google_api_key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is required when llm_provider is 'google'."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.model_name,
        temperature=settings.llm_temperature,
        google_api_key=settings.google_api_key,
        convert_system_message_to_human=True,
    )


def _create_ollama_llm(settings: Settings) -> BaseChatModel:
    """
    Create a chat model backed by a locally running Ollama server.

    No API key exists for this provider by design — the model runs on
    the same machine, so there is nothing to authenticate against. This
    is what makes the app runnable with zero credentials and zero cost,
    and it keeps document contents on the local machine, which matters
    for anything confidential.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.model_name,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,
    )


# Registry mapping provider enum to factory function
_FACTORY_MAP = {
    LLMProvider.OPENAI: _create_openai_llm,
    LLMProvider.GOOGLE: _create_google_llm,
    LLMProvider.OLLAMA: _create_ollama_llm,
}


@lru_cache()
def get_llm() -> BaseChatModel:
    """
    Return a cached LLM instance based on configuration.

    The model client is created once and reused. This is safe because
    LangChain chat models are stateless — conversation state is managed
    externally via message history.

    Returns:
        A LangChain BaseChatModel instance.

    Raises:
        ConfigurationError: If the provider is unknown or API key missing.
        LLMError: If the model fails to initialize.
    """
    settings = get_settings()
    provider = settings.llm_provider

    factory = _FACTORY_MAP.get(provider)
    if factory is None:
        raise ConfigurationError(
            f"Unknown LLM provider: '{provider.value}'. "
            f"Supported: {[p.value for p in LLMProvider]}"
        )

    try:
        model = factory(settings)
        logger.info(
            "llm_initialized",
            provider=provider.value,
            model=settings.model_name,
            temperature=settings.llm_temperature,
        )
        return model
    except ConfigurationError:
        raise
    except Exception as e:
        logger.error(
            "llm_init_failed",
            provider=provider.value,
            model=settings.model_name,
            error=str(e),
        )
        raise LLMError(
            f"Failed to initialize {provider.value} LLM: {e}"
        ) from e
