"""Persist a Chroma collection to disk and reload it."""

from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

persist_dir = Path(__file__).resolve().parent / "data" / "chroma"
persist_dir.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(path=str(persist_dir))
collection = client.get_or_create_collection(
    "persisted_notes",
    embedding_function=DefaultEmbeddingFunction(),
)
collection.upsert(
    ids=["note-1"],
    documents=["Persistent collections survive process restarts."],
)

reloaded = chromadb.PersistentClient(path=str(persist_dir)).get_collection(
    "persisted_notes",
    embedding_function=DefaultEmbeddingFunction(),
)
print(f"stored documents: {reloaded.count()}")
print(reloaded.get(ids=["note-1"])["documents"][0])
