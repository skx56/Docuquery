import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class Settings(BaseSettings):
    embedding_model: Literal["all-minilm:latest", "qwen3-embedding:0.6b"] = (
        "qwen3-embedding:0.6b"
    )
    primary_model: Literal["llama3.2:3b", "qwen3:8b"] = "qwen3:8b"
    fallback_model: Literal["llama3.2:3b", "qwen3:8b"] = "llama3.2:3b"
    rate_limit: str = "20/minute"
    redis_url: str = Field("redis://127.0.0.1:6379/0", repr=False)
    cache_ttl_seconds: int = Field(300, ge=0)
    max_retries: int = Field(2, ge=0, le=5)
    supabase_database_url: str | None = None


@lru_cache
def get_settings():
    return Settings()


OLLAMA_URL = (
    "http://host.docker.internal:11434"
    if os.getenv("IN_CONTAINER") == "1"
    else "http://127.0.0.1:11434"
)


def chat_model(name=None):
    name = name or get_settings().primary_model
    return ChatOllama(
        model=name,
        temperature=0,
        reasoning=False if name.startswith("qwen3") else None,
        num_ctx=8192,
        num_predict=512,
        base_url=OLLAMA_URL,
        client_kwargs={"trust_env": False, "timeout": 180},
    )


def encoder(name=None):
    return OllamaEmbeddings(
        model=name or get_settings().embedding_model,
        base_url=OLLAMA_URL,
        client_kwargs={"trust_env": False, "timeout": 180},
    )
