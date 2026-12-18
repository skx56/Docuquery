"""Inspect local vectors and reuse embeddings during a run."""

import numpy as np
from langchain_classic.embeddings.cache import CacheBackedEmbeddings
from langchain_classic.storage import InMemoryByteStore

from .config import encoder


def basic_embeddings(text, embeddings):
    vector = embeddings.embed_query(text)
    print(f"Dimensions: {len(vector)}, norm: {np.linalg.norm(vector):.4f}")
    return vector


def batch_embeddings(texts, embeddings):
    return embeddings.embed_documents(texts)


def similarity_search(query, texts, embeddings):
    vectors = np.array(batch_embeddings(texts, embeddings))
    target = np.array(basic_embeddings(query, embeddings))
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(target)
    scores = (vectors @ target) / np.maximum(norms, 1e-12)
    return sorted(zip(texts, scores), key=lambda pair: pair[1], reverse=True)


def embedding_caching(embeddings):
    return CacheBackedEmbeddings.from_bytes_store(
        embeddings,
        InMemoryByteStore(),
        query_embedding_cache=True,
        key_encoder="sha256",
        batch_size=32,
    )


if __name__ == "__main__":
    cached = embedding_caching(encoder())
    for text, score in similarity_search(
        "warranty", ["Equipment coverage", "Network setup"], cached
    ):
        print(f"{score:.3f} {text}")
