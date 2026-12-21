"""Chroma collection using the local default embedding function."""

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

client = chromadb.Client()
collection = client.get_or_create_collection(
    "local_embeddings",
    embedding_function=DefaultEmbeddingFunction(),
)

collection.upsert(
    ids=["policy", "billing"],
    documents=[
        "Employees may cancel a subscription from the account page.",
        "Invoices are emailed on the first business day of each month.",
    ],
)

result = collection.query(query_texts=["How do I end my plan?"], n_results=1)
print(result["documents"][0][0])
