# Docuquery

Ask questions about PDF, Markdown and text documents from the terminal. Inspect the exact excerpts used to generate an answer, including the filename and page number.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). Open Ollama or start `ollama serve`. From the repository root, download the models once and install the dependencies.

```sh
ollama pull all-minilm:latest
ollama pull qwen3:8b
uv sync --locked
```

The optional chat fallback uses `ollama pull llama3.2:3b`. No API key or account is required. The default configuration works without an environment file. To customize the chat service, copy `.env.example` to `.env` and edit the values.

Try the included handbook.

```sh
uv run python -m app "How do I resolve E_LINK_42?" --show-context
uv run python -m app "Are engraved products returnable?" --agentic
uv run python -m app "How long is the warranty?" --directory ./documents --source handbook.md
```

The first query should retrieve the troubleshooting section of `handbook.md`. Check that the answer tells you to reseat the cable and restart the modem before the router. Citations are model-generated. Use `--show-context` to verify them.

## How a query runs

1. Read each text file or PDF page and split it into chunks of up to 500 characters with up to 50 characters of overlap. Scanned PDFs need text extraction first.
2. Embed the chunks with MiniLM through local Ollama and index them in an in-memory Chroma collection. Build a BM25 keyword index over the same passages.
3. Combine both rankings with reciprocal rank fusion. Select up to three passages and pack complete excerpts into a 6,000-byte budget.
4. Pass the question and labeled excerpts to the model. With `--agentic`, LangGraph checks whether the evidence suffices, tries a rewritten query once if needed, then answers or abstains.

| Option | Use it when |
| --- | --- |
| `--semantic` | Topic changes are better boundaries than paragraph breaks. |
| `--contextual` | A chunk needs surrounding text to identify its subject. Generated descriptions help search. Answers use original text. |
| `--parent` | A matching passage depends on a nearby condition. Use vector search to expand matched child chunks to their parent sections (up to 800 characters). |
| `--multi` | Users phrase the same question in different ways. Ask for two rewrites and also search the original. |
| `--compress` | Long passages contain few useful lines. Keep only verbatim selections. |
| `--source` | Restrict results to a relative filename. All files in the directory are still indexed. |

**Local execution.** Each query rebuilds the in-memory index. Embeddings and generation run on your machine. Model downloads need internet access and local inference uses memory, storage and electricity. Remote tracing is disabled. Optional retrieval strategies increase processing time.

### Persistent vectors

For optional local persistence, enable the vector extension on your own local PostgreSQL database, set `SUPABASE_DATABASE_URL` to a `postgresql+psycopg://` connection string and run the following.

```sh
uv run --extra postgres python -m app "What does the warranty cover?" --postgres
```

This writes documents, metadata and embeddings to PostgreSQL. A changed corpus creates another collection. Old collections remain until removed by the database operator. Local keyword rankings are rebuilt each run.

## Chat service

The separate stateless chat service answers general prompts. It has no access to the document directory. A thread ID partitions cache keys and carries no conversation memory.

```sh
uv run uvicorn app.main:app --port 8000
# From another terminal
curl http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"message":"Explain cosine similarity","thread_id":"demo"}'
```

Open `/docs` for the interactive API. Repeat the same request to see a cache hit. Check `/health` for process readiness, `/metrics` for latency, errors and token use, and `/cache/stats` for cache activity. Health checks do not load or test the models.

The service limits requests per IP, masks common contact details, checks for some injection patterns and tries a fallback model after provider errors. These checks are heuristic. Cache entries, rate limits and metrics are process-local. Add authenticated access and restrict diagnostics before exposing the service publicly. Requests consume local compute resources.

Run the API in a container with `docker compose up --build`. Ollama must be reachable from the container at `host.docker.internal:11434`. If it only listens on loopback, run Uvicorn directly.

## Verify

```sh
uv run pytest -q
uv run ruff check app tests
```

Tests use local embeddings, real Chroma collections and simulated model replies. They require no API key. The standalone helpers in `app/late_chunking.py` and `app/multimodal_rag.py` take precomputed vectors. The in-memory graph utilities in `app/graphrag_intro.py` accept relationship triples. These utilities run independently of the document CLI.
