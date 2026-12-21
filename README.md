# Docuquery

**[Open the live workspace](https://skx56.github.io/Docuquery/)** · [Architecture](#architecture) · [Run locally](#run-locally)

Ask questions about PDF, Markdown and text documents. Open a citation to read the passage and page behind an answer.

## [Production RAG workspace](Production-RAG/)

Open the [setup guide and file map](Production-RAG/README.md) for the standalone Python projects adapted from Paulo Dichone’s repositories. These examples use their original model providers. The live workspace runs separately.

### Try it in a minute

1. Upload a text-based PDF, Markdown or TXT file. Click its name to preview the extracted text or remove the file.
2. Ask a short factual question in English. Open the citation to verify the answer in context.
3. With several documents loaded, uncheck files to narrow the search.

| Mode | Where it runs | How the answer is produced |
| --- | --- | --- |
| Smart answers | GitHub Pages or localhost | MiniLM cosine similarity and normalized BM25 rank passages. TinyRoBERTa trained on SQuAD 2 extracts a short answer from up to three candidates. Check the citation, as models can make mistakes. |
| Keyword search | GitHub Pages or localhost | Instant BM25 excerpts without model downloads. |
| Browser AI | Compatible WebGPU browsers | Optional Qwen 2.5 0.5B generation over retrieved passages. Downloads several hundred MB on first use. Choose Keyword search for excerpts if unavailable. |
| Deep search | GitHub Pages or localhost | MiniLM and BM25 retrieve up to 20 candidates. BGE reranks multiple candidates before TinyRoBERTa checks up to five. Allow up to 400 MB for initial downloads. |
| Local RAG | FastAPI on your machine | Qwen3 embeddings, Chroma, BM25, reciprocal rank fusion, BGE reranking and Qwen 3 through Ollama. |

The hosted site sends no document text to a server. It loads PDF.js, Transformers.js and optional WebLLM from a CDN. Smart answers downloads about 105 MB of model weights on first use and reuses passage embeddings in a browser worker. If the models cannot load, the UI labels the fallback. Generic overview requests show selected excerpts. Smart answers accepts questions up to 300 characters. Use Keyword search for raw excerpts. Reload to clear the workspace. Local RAG sends selected text to the local FastAPI process. Local RAG includes the preceding question for likely follow-ups with the same sources. It checks that supporting quotes occur in retrieved text. This cannot guarantee the model interpreted them correctly. The UI accepts up to 10 MB per file and 200 selected pages totaling up to 500,000 characters in browser modes or 100,000 in Local RAG. Image-only scans require OCR before upload.

## Architecture

### System overview

```mermaid
flowchart TB
    User([Reader]) --> UI["Document workspace"]
    Pages["GitHub Pages · static assets"] -.-> UI
    UI --> Parse["PDF.js / text reader"]
    Parse --> Select["Selected pages + question"]
    Select -->|Smart answers| Search["MiniLM + BM25"]
    Search -->|Deep search| BGE["BGE reranker"] --> Reader
    Search --> Reader["TinyRoBERTa"]
    Select -->|Keyword search| Keywords["BM25"]
    Keywords --> Result
    Reader -->|Answer or excerpts| Result["Answer and expandable sources"]
    Search -->|Optional| GPU["WebGPU · Qwen 2.5"]
    GPU --> Result
    Select -->|Local server only| API["FastAPI · POST /api/ask"]
    API --> RAG["LangChain · hybrid retrieval"]
    RAG --> Ranker["BGE reranker"] --> LLM["Ollama · Qwen 3"]
    LLM --> Result
    classDef rust fill:#fce7da,stroke:#ae502f,color:#552b19
    classDef teal fill:#e1f0e8,stroke:#50826d,color:#1f4937
    class UI,Result rust
    class API,RAG,LLM teal
```

### Local indexing and retrieval

```mermaid
flowchart LR
    Docs["Pages"] --> Split["Recursive chunks<br/>500 chars · 50 overlap"]
    Split --> Embed["Qwen3 embeddings"] --> DB[("Chroma")]
    Split --> BM["BM25 index"]
    Q["Question"] --> V["Query embedding"] --> DB
    Q --> BM
    DB --> R["Reciprocal rank fusion"]
    BM --> R
    R --> B["BGE · up to 20 candidates"] --> C["Top 5 excerpts<br/>Source + page"]
    C --> P["Prompt"]
    Q --> P
    P --> A["Qwen 3 answer"]
```

The web endpoint builds a fresh index per request and releases the collection after answering. The CLI additionally supports persistent pgvector storage, parent retrieval, query expansion, compression and agentic retries. General chat uses a separate endpoint.

### Request lifecycle

```mermaid
sequenceDiagram
    actor Reader
    participant UI as Local workspace
    participant API as FastAPI
    participant Index as Chroma + BM25
    participant Model as Ollama
    Reader->>UI: Choose sources and ask
    UI->>API: POST /api/ask with page text
    API->>API: Validate size, rate and question
    API->>Model: Embed chunks and query
    Model-->>API: Qwen3 vectors
    API->>Index: Rank dense and lexical matches
    Index-->>API: Source passages
    API->>API: Rerank passages with BGE
    alt Evidence fits the prompt
        API->>Model: Question and labeled excerpts
        Model-->>API: Generated answer and quotes
        API->>API: Match quotes to source text
        API->>Model: Check support for the answer
        Model-->>API: Accept or abstain
    else No usable excerpts
        API->>API: Return insufficient evidence
    end
    API->>Index: Delete temporary collection
    API-->>UI: Answer and source passages
    Reader->>UI: Expand a citation
```

### Agentic retrieval and general chat

```mermaid
flowchart TB
    subgraph cli["CLI · --agentic"]
      A["Question"] --> R["Retrieve passages"] --> B["Grade each passage and average scores"]
      B -->|Mean ≥ 0.5 or final attempt with evidence| C["Generate answer"]
      B -->|Low mean and retry available| D["Rewrite query"]
      D --> R
      B -->|Retries exhausted without evidence| E["Abstain"]
    end
    subgraph chat["POST /chat · no document access"]
      F["Validate and mask input"] --> G{"Redis cache hit?"}
      G -->|Yes| H["Return cached response"]
      G -->|Miss or offline| I["Qwen 3"]
      I -->|Provider failure| J["Llama 3.2"]
      J -->|Failure| K["HTTP 503"]
      I -->|Success| L["Mask output and write to Redis with TTL"]
      J -->|Success| L
    end
```

## Run locally

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). Open Ollama or start `ollama serve`. From the repository root, download the models once and install the dependencies.

```sh
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:8b
uv sync --locked
uv run python -m app.rerank
```

The reranker downloads public quantized BGE weights on first use. For a lighter embedding model, run `ollama pull all-minilm:latest` and set `EMBEDDING_MODEL=all-minilm:latest`. With both embedding models installed, run `uv run python -m tools.benchmark` to compare retrieval on 20 synthetic questions. This measures passage ranking only.

The optional chat fallback uses `ollama pull llama3.2:3b`. No API key or account is required. The default configuration works without an environment file. To customize the chat service, copy `.env.example` to `.env` and edit the values.

Start the local workspace with `uv run uvicorn app.main:app --port 8000` and open [localhost:8000](http://127.0.0.1:8000/). Select **Local RAG** for the full pipeline.

Alternatively, query the included handbook from the terminal.

```sh
uv run python -m app "How do I resolve E_LINK_42?" --show-context
uv run python -m app "Are engraved products returnable?" --agentic
uv run python -m app "How long is the warranty?" --directory ./documents --source handbook.md
```

The first query should retrieve the troubleshooting section of `handbook.md`. Check that the answer tells you to reseat the cable and restart the modem before the router. Citations are model-generated. Use `--show-context` to verify them.

## How a local query runs

1. Read each text file or PDF page and split it into chunks of up to 500 characters with up to 50 characters of overlap. Scanned PDFs need text extraction first.
2. Embed the chunks with the configured embedding model through local Ollama and index them in an in-memory Chroma collection. Build a BM25 keyword index over the same passages.
3. Combine both rankings with reciprocal rank fusion. Rerank up to 20 candidates with BGE and keep up to five. The CLI packs excerpts into a 6,000-byte budget. The web workspace checks exact quotes and asks the model to verify the answer before displaying it.
4. Pass the question and labeled excerpts to the model. With `--agentic`, LangGraph checks whether the evidence suffices, tries up to two rewritten queries if needed, then answers or abstains.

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

## Chat service and Redis

`POST /chat` answers general prompts and shares replies across FastAPI workers through Redis. The document endpoint `/api/ask`, the CLI and the hosted browser workspace do not use this cache.

For local Ollama, start Redis in Docker and run FastAPI on the host.

```sh
docker compose up -d --wait redis
uv run uvicorn app.main:app --port 8000
# From another terminal
curl http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"message":"Explain cosine similarity","thread_id":"demo"}'
```

Open `/docs` for the interactive API. Repeat the same request to see a cache hit. Check `/health` for process readiness, `/metrics` for latency, errors and token use, and `/cache/stats` for cache activity. Health checks do not load or test the models.

Redis defaults to `redis://127.0.0.1:6379/0` on the host. Set `REDIS_URL` in `.env` to use a different instance. Compose uses its internal `redis` service and publishes port 6379 only on loopback. The default TTL is 300 seconds. Set `CACHE_TTL_SECONDS=0` to bypass the cache. If Redis is unavailable, the API runs inference as usual and `/cache/stats` reports `unavailable`.

Keys include the model configuration and a digest of the thread ID and masked message. Redis holds the masked answer and serving model. The thread ID provides neither authentication nor conversation memory. The Compose cache uses a 128 MB memory limit with volatile LRU eviction and no disk persistence. Entries survive an API restart while Redis stays up and the TTL remains valid.

The service limits requests per IP, masks common contact details, checks for some injection patterns and tries a fallback model after provider errors. These checks are heuristic. Redis shares cache entries and hit/miss counts. Rate limits and `/metrics` remain process-local. Add authenticated access and restrict diagnostics before exposing the service publicly. Requests consume local compute resources.

Run the API in a container with `docker compose up --build`. Ollama must be reachable from the container at `host.docker.internal:11434`. If it only listens on loopback, run Uvicorn directly.

## Verify

```sh
uv run pytest -q
node --test tests/browser.test.mjs
uv run ruff check app tests
```

The default suite uses a Redis test double. To check cross-client reads and expiry against an isolated Redis server, start the Redis service and run `TEST_REDIS_URL=redis://127.0.0.1:6379/1 uv run pytest tests/test_cache.py`.

Tests use local embeddings, real Chroma collections and simulated model replies. They require no API key. The standalone helpers in `app/late_chunking.py` and `app/multimodal_rag.py` take precomputed vectors. The in-memory graph utilities in `app/graphrag_intro.py` accept relationship triples. These utilities run independently of the document CLI.

### Optional local examples

The application runs independently of the four source checkouts. To prepare the standalone scripts locally, provide full Git clones in order (core, vector search, API, advanced). The preparation tool reads the pinned revisions listed in `tools/prepare_examples.py`, switches model calls to Ollama, and leaves the original checkouts untouched.

```sh
uv sync --extra examples --extra postgres
.venv/bin/python tools/prepare_examples.py /path/to/core /path/to/vectors /path/to/api /path/to/advanced
.venv/bin/python -m tools.ask_local ./documents "How long is the warranty?"
(cd examples_local/core && ../../.venv/bin/python rag_pipeline.py)
(cd examples_local/api && ../../.venv/bin/python -m uvicorn app.main:app --port 8001)
```

The local runner passes your documents to the prepared LangGraph workflow. It prints excerpts and model decisions to the terminal. Use trusted files. The separate example API uses its original in-process cache. Docuquery's main API uses Redis. Remote tracing stays off by default. The PostgreSQL examples need a pgvector database, and the pooling example expects a `documents` table.
