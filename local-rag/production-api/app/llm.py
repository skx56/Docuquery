"""Chat model factory for Ollama or OpenAI."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.config import Settings, get_settings


def create_chat_model(model_name: str, settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    if settings.llm_provider == "openai":
        return ChatOpenAI(
            model=model_name,
            temperature=0,
            timeout=30,
            max_retries=0,
            api_key=settings.openai_api_key,
        )
    kwargs = {
        "model": model_name,
        "temperature": 0,
        "num_ctx": 8192,
        "num_predict": 512,
        "base_url": settings.ollama_base_url,
        "client_kwargs": {"trust_env": False, "timeout": 180},
    }
    if model_name.startswith("qwen3"):
        kwargs["reasoning"] = False
    return ChatOllama(**kwargs)