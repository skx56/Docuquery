from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

from .local import LocalChat, LocalEmbeddings

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class Settings(BaseSettings):
    primary_model: Literal["llama3.2:3b", "qwen3:8b"] = "qwen3:8b"
    fallback_model: Literal["llama3.2:3b", "qwen3:8b"] = "llama3.2:3b"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = Field(300, ge=0)
    max_retries: int = Field(2, ge=0, le=5)
    supabase_database_url: str | None = None


@lru_cache
def settings():
    return Settings()


def chat_model(name=None):
    return LocalChat(name or settings().primary_model, settings().max_retries)


def encoder():
    return LocalEmbeddings()
