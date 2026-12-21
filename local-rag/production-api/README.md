# production-api

Course capstone from [Production RAG with LangChain & Vector Databases](https://youtu.be/mHxLXzYjQRE): a document RAG service plus the production chat API. On startup it loads `documents/`, chunks and embeds them, and answers `/ask` from hybrid retrieval.

## Setup

```sh
cd /Users/saksham56/Developer/production-rag/production-api
cp .env.example .env
uv sync
```

Default LLM stack is **local Ollama** (`qwen3:8b` primary, `llama3.2:3b` fallback). Ensure Ollama is running:

```sh
ollama pull qwen3:8b
ollama pull llama3.2:3b
```

For OpenAI instead, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`.

## Run

```sh
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Try:

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What is retrieval-augmented generation in one sentence?","thread_id":"demo"}'
curl http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long is the warranty?"}'
uv run python -m app "What should I do for E_LINK_42?"
```

Workspace: http://127.0.0.1:8000/
Docs: http://127.0.0.1:8000/docs

## Test

```sh
uv run pytest -q
```

## Docker

```sh
docker compose up --build
```

Ollama must be reachable at `host.docker.internal:11434` from the container.