"""
Raw embedding call, matching the embedding-dimensions lesson.

Uses OpenAI when OPENAI_API_KEY is set. Otherwise embeds locally with Ollama
so the dimension and vector preview can still be inspected.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def embed_with_openai(text: str) -> list[float]:
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.embeddings.create(input=text, model="text-embedding-3-small")
    return response.data[0].embedding


def embed_with_ollama(text: str) -> list[float]:
    from langchain_ollama import OllamaEmbeddings

    model = os.getenv("EMBEDDING_MODEL", "all-minilm:latest")
    return OllamaEmbeddings(model=model).embed_query(text)


def main() -> None:
    text = "Your text string goes here"
    if os.getenv("OPENAI_API_KEY", "").strip():
        vector = embed_with_openai(text)
        provider = "openai/text-embedding-3-small"
    else:
        vector = embed_with_ollama(text)
        provider = "ollama"

    print(f"provider: {provider}")
    print(f"dimensions: {len(vector)}")
    print(f"first_8: {vector[:8]}")


if __name__ == "__main__":
    main()
