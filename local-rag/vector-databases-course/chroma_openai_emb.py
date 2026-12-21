"""Chroma collection that uses OpenAI embeddings when a key is available."""

import os

import chromadb
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY", "").strip()
if not api_key:
    raise SystemExit(
        "Set OPENAI_API_KEY to run the OpenAI embedding demo, "
        "or use chroma_emb.py for the local embedding path."
    )

from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

client = chromadb.Client()
collection = client.get_or_create_collection(
    "openai_embeddings",
    embedding_function=OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
    ),
)
collection.upsert(
    ids=["sku"],
    documents=["SKU-7742X is the flagship router with gigabit ports."],
)
result = collection.query(query_texts=["flagship router sku"], n_results=1)
print(result["documents"][0][0])
