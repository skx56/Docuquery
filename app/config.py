from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class Settings(BaseSettings):
    primary_model: str = "gpt-4o-mini"
    fallback_model: str = "gpt-4o"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = Field(300, ge=0)
    max_retries: int = Field(2, ge=0, le=5)
    supabase_database_url: str | None = None


@lru_cache
def settings():
    return Settings()


def chat_model(name=None):
    return ChatOpenAI(
        model=name or settings().primary_model,
        temperature=0,
        max_retries=settings().max_retries,
        timeout=30,
    )


def encoder():
    return OpenAIEmbeddings(model="text-embedding-3-small", timeout=30)
