from tools.prepare_examples import adapt


def test_embedding_conversion_preserves_cache():
    code = adapt(
        "embeddings_deep.py",
        """from langchain_openai.embeddings import OpenAIEmbeddings
from ollama import embeddings
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
vector = embeddings.embed_query("test")
cached = cached_embeddings.embed_documents(["test"])
""",
    )
    assert "langchain_openai" not in code
    assert 'OllamaEmbeddings(model="all-minilm:latest")' in code
    assert "vector = embeddings_model.embed_query" in code
    assert "cached = cached_embeddings.embed_documents" in code


def test_local_model_defaults():
    code = adapt(
        "app/config.py",
        """class Settings:
    openai_api_key: str
    primary_model: str = "gpt-4o-mini"
    fallback_model: str = "gpt-4o-mini"
    langchain_tracing_v2: bool = True
""",
    )
    assert "openai_api_key" not in code
    assert 'primary_model: str = "qwen3:8b"' in code
    assert 'fallback_model: str = "llama3.2:3b"' in code
    assert "langchain_tracing_v2: bool = False" in code
