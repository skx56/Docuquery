from app import local


def test_chat_maps_roles_and_counts_usage(monkeypatch):
    def respond(path, body, retries):
        assert path == "/api/chat"
        assert body["messages"] == [
            {"role": "system", "content": "task"},
            {"role": "user", "content": "query"},
        ]
        assert body["think"] is False
        return {
            "message": {"content": "answer"},
            "prompt_eval_count": 4,
            "eval_count": 2,
        }

    monkeypatch.setattr(local, "request", respond)
    model = local.LocalChat("qwen3:8b", 2)
    result = model.invoke([("system", "task"), ("human", "query")])
    assert result.text == "answer"
    assert result.usage_metadata["total_tokens"] == 6


def test_embedding_order(monkeypatch):
    def embed(path, body):
        assert path == "/api/embed"
        assert len(body["input"]) <= 32
        return {"embeddings": [[int(t)] for t in body["input"]]}

    monkeypatch.setattr(local, "request", embed)
    vectors = local.LocalEmbeddings().embed_documents([str(i) for i in range(40)])
    assert vectors == [[i] for i in range(40)]
