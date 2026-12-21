"""Centralized configuration via pydantic-settings."""

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    llm_provider: Literal["ollama", "openai"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    openai_api_key: str = Field(default="", repr=False)

    primary_model: str = "qwen3:8b"
    fallback_model: str = "llama3.2:3b"
    openai_primary_model: str = "gpt-4o-mini"
    openai_fallback_model: str = "gpt-4o-mini"

    langchain_tracing_v2: bool = False
    langchain_api_key: str = Field(default="", repr=False)
    langchain_project: str = "production-api"

    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_retries: int = 3
    embedding_model: str = "all-minilm:latest"
    chroma_dir: str = "./data/chroma"
    chroma_collection: str = "production_documents"
    documents_dir: str = "./documents"
    retrieval_k: int = 4

    model_config = {"env_file": ".env", "extra": "ignore"}

    @model_validator(mode="after")
    def apply_provider_defaults(self):
        if self.llm_provider == "openai":
            if not self.openai_api_key:
                self.llm_provider = "ollama"
            else:
                if self.primary_model in ("qwen3:8b", "llama3.2:3b"):
                    self.primary_model = self.openai_primary_model
                if self.fallback_model in ("qwen3:8b", "llama3.2:3b"):
                    self.fallback_model = self.openai_fallback_model
        if os.getenv("IN_CONTAINER") == "1" and self.llm_provider == "ollama":
            self.ollama_base_url = "http://host.docker.internal:11434"
        if self.langchain_api_key:
            os.environ.setdefault("LANGCHAIN_API_KEY", self.langchain_api_key)
        os.environ["LANGCHAIN_TRACING_V2"] = (
            "true" if self.langchain_tracing_v2 and self.langchain_api_key else "false"
        )
        os.environ.setdefault("LANGCHAIN_PROJECT", self.langchain_project)
        return self

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()