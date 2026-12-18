# Docuquery

Ask questions about PDF, Markdown and text documents from the terminal. Inspect the exact excerpts used to generate an answer, including the filename and page number.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.

```sh
uv sync --locked
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The example handbook is ready to query.

```sh
uv run python -m app "How do I resolve E_LINK_42?" --show-context
uv run python -m app "Are engraved products returnable?" --agentic
uv run python -m app "How long is the warranty?" --directory ./documents --source handbook.md
```

The first query should retrieve the troubleshooting section of `handbook.md`. Check that the answer tells you to reseat the cable and restart the modem before the router. Citations are model-generated. Use `--show-context` to verify them.

## How a query runs

1. Read each text file or PDF page and split it into chunks of up to 500 characters with up to 50 characters of overlap. Scanned PDFs need text extraction first.
2. Embed the chunks with OpenAI and index them in an in-memory Chroma collection. Build a BM25 keyword index over the same passages.
3. Combine both rankings with reciprocal rank fusion. Select up to three passages and pack complete excerpts into a 6,000-byte budget.
4. Pass the question and labeled excerpts to the model. With `--agentic`, LangGraph checks whether the evidence suffices, tries a rewritten query once if needed, then answers or abstains.

| Option | Use it when |
| --- | --- |
| `--semantic` | Topic changes are better boundaries than paragraph breaks. |
| `--contextual` | A chunk needs surrounding text to identify its subject. Generated descriptions help search. Answers use original text. |
| `--parent` | A matching passage depends on a nearby condition. Retrieve the full page when it fits. |
| `--multi` | Users phrase the same question in different ways. Search up to three variants. |
| `--compress` | Long passages contain few useful lines. Keep only verbatim selections. |
| `--source` | Restrict results to a relative filename. All files in the directory are still indexed. |

**Data and cost.** Each local run reindexes the selected directory. Text is sent to OpenAI for embeddings and answering. Optional strategies may add model calls. Use a dedicated folder containing only documents you can share with the provider. Tracing is off by default. Setting `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` can send prompts and excerpts to LangSmith.

### Persistent vectors

Enable the vector extension on a PostgreSQL database, set `SUPABASE_DATABASE_URL` to a `postgresql+psycopg://` connection string and run the following.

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

Open `/docs` for the interactive API. Repeat the same request to see a cache hit. Check `/health` for process readiness, `/metrics` for latency, errors and token use, and `/cache/stats` for cache activity. Health checks do not contact OpenAI.

The service limits requests per IP, masks common contact details, checks for some injection patterns and tries a fallback model after provider errors. These checks are heuristic. Cache entries, rate limits and metrics are process-local. Add authenticated access and restrict diagnostics before exposing the service publicly. Anyone with access can incur model costs.

Run the API in a container with `docker compose up --build`. The Render blueprint reads the provider key from a deployment secret.

## Verify

```sh
uv run pytest -q
uv run ruff check app tests
```

Tests use local embeddings, real Chroma collections and simulated model replies. They require no API key. The vector math and graph utilities in `app/strategies.py` accept precomputed inputs. They do not provision a vision encoder or graph database.
