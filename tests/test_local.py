from unittest.mock import Mock

from app.config import chat_model, encoder
from app.embeddings_deep import embedding_caching, similarity_search


def test_models_are_local():
    for model in (chat_model(), encoder()):
        assert model.base_url in (
            "http://127.0.0.1:11434",
            "http://host.docker.internal:11434",
        )


def test_embedding_cache():
    provider = Mock()
    provider.embed_documents.return_value = [[1.0, 0.0], [0.0, 1.0]]
    provider.embed_query.return_value = [0.0, 1.0]
    cached = embedding_caching(provider)
    for _ in range(2):
        assert similarity_search("q", ["a", "b"], cached)[0] == ("b", 1.0)
    assert provider.embed_documents.call_count == 1
    assert provider.embed_query.call_count == 1
