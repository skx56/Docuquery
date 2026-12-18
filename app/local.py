"""Local Ollama clients for LangGraph and Chroma."""

import os

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

HOST = (
    "http://host.docker.internal:11434"
    if os.getenv("IN_CONTAINER") == "1"
    else "http://127.0.0.1:11434"
)


def request(path, payload, retries=2):
    with httpx.Client(
        base_url=HOST,
        transport=httpx.HTTPTransport(retries=retries),
        timeout=180,
        trust_env=False,
    ) as client:
        response = client.post(path, json=payload)
        response.raise_for_status()
        return response.json()


class LocalEmbeddings(Embeddings):
    def embed_documents(self, texts):
        vectors = []
        for offset in range(0, len(texts), 32):
            batch = texts[offset : offset + 32]
            result = request(
                "/api/embed", {"model": "all-minilm:latest", "input": batch}
            )
            vectors.extend(result["embeddings"])
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class LocalChat:
    def __init__(self, name, retries):
        self.model_name = name
        self.retries = retries

    def invoke(self, prompt):
        pairs = [("user", prompt)] if isinstance(prompt, str) else prompt
        messages = [
            {"role": "user" if role == "human" else role, "content": content}
            for role, content in pairs
        ]
        body = {
            "model": self.model_name,
            "stream": False,
            "messages": messages,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 512},
        }
        if self.model_name.startswith("qwen3"):
            body["think"] = False
        data = request("/api/chat", body, self.retries)
        sent, received = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        return AIMessage(
            content=data["message"]["content"],
            usage_metadata={
                "input_tokens": sent,
                "output_tokens": received,
                "total_tokens": sent + received,
            },
        )
