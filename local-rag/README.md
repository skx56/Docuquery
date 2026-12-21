# Production RAG course projects

Local rebuild of the freeCodeCamp course [Production RAG with LangChain & Vector Databases](https://youtu.be/mHxLXzYjQRE), organized the way the lessons appear on screen.

## Projects

| Folder | What the video builds |
| --- | --- |
| `langc-course/` | Document loaders, splitters, embeddings, Chroma, RAG, debugging, LangSmith, cost, monitoring |
| `chroma-db/` | First Chroma collection and similarity query |
| `vector-databases-course/` | Raw embeddings, Chroma variants, hybrid search, semantic chunking, pgvector/Supabase |
| `production-api/` | Complete RAG service: ingest documents, hybrid retrieve, answer with sources, plus chat, security, cache, and metrics |
| `fcc-production-rag/` | Long context vs RAG, contextual retrieval, late chunking, agentic RAG, GraphRAG, multimodal RAG |

Screenshot gallery from the course video: `video-code-screenshots/index.html`.

## Setup

```sh
cd /Users/saksham56/Developer/production-rag
cp .env.example .env
uv sync
```

Ollama should be running with `qwen3:8b`, `llama3.2:3b`, and `all-minilm:latest`.

```sh
uv run python langc-course/hello.py
uv run python chroma-db/app.py
uv run python langc-course/rag_pipeline.py
uv run python vector-databases-course/hybrid_search/final_production.py
uv run python fcc-production-rag/04_agentic_rag.py
```

## Capstone API

```sh
cd production-api
cp .env.example .env
uv sync
uv run pytest -q
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the live workspace at http://127.0.0.1:8000/ or the API docs at http://127.0.0.1:8000/docs.

Ask the indexed handbook:

```sh
curl http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long is the warranty?"}'

uv run python -m app "What should I do for E_LINK_42?"
```
