# Docuquery

**[Open the live workspace](https://skx56.github.io/Docuquery/)** · [Architecture](#architecture) · [Run locally](#run-locally)

Ask questions about PDF, Markdown and text documents. Open a citation to read the passage and page behind an answer.

### Try it in a minute

1. Open the workspace and choose **What’s the limit for hotel stays?** Check the three cities with higher limits in the Travel Policy citation.
2. Uncheck Travel Policy and ask the same question again to see how the available evidence changes.
3. Upload a text-based PDF, Markdown or TXT file. The first upload deselects the samples. Click a filename to preview or remove it.

| Mode | Where it runs | How the answer is produced |
| --- | --- | --- |
| Browser search | GitHub Pages or localhost | BM25 keyword search with heading boosts and a small synonym list. Displays the highest-ranked passage verbatim. |
| Browser AI | Compatible WebGPU browsers | Optional Qwen 2.5 0.5B generation over retrieved passages. Downloads several hundred MB on first use. Falls back to excerpts if unavailable. |
| Local RAG | FastAPI on your machine | MiniLM embeddings, Chroma, BM25, reciprocal rank fusion and Qwen 3 through Ollama. |

The hosted site sends no document text to a server. It loads PDF.js and optional WebLLM from a CDN and downloads model assets for Browser AI. Reload to clear the workspace. Local RAG sends selected text to the local FastAPI process. Each question is independent. The UI accepts up to 10 MB per file and 200 selected pages totaling up to 100,000 characters per request.

## Architecture

### System overview

```mermaid
flowchart TB
    User([Reader]) --> UI["Document workspace"]
    Pages["GitHub Pages · static assets"] -.-> UI
    UI --> Parse["PDF.js / text reader"]
    Parse --> Select["Selected pages + question"]
    Select -->|Browser| Search["BM25 passage ranking"]
    Search -->|Direct excerpts| Result["Answer and expandable sources"]
    Search -->|Optional| GPU["WebGPU · Qwen 2.5"]
    GPU --> Result
    Select -->|Local server only| API["FastAPI · POST /api/ask"]
    API --> RAG["LangChain · hybrid retrieval"]
    RAG --> LLM["Ollama · Qwen 3"]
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
    Split --> Embed["MiniLM"] --> DB[("Chroma")]
    Split --> BM["BM25 index"]
    Q["Question"] --> V["Query embedding"] --> DB
    Q --> BM
    DB --> R["Reciprocal rank fusion"]
    BM --> R
    R --> C["Top 3 excerpts<br/>Source + page"]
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
    Model-->>API: MiniLM vectors
    API->>Index: Rank dense and lexical matches
    Index-->>API: Source passages
    alt Evidence fits the prompt
        API->>Model: Question and labeled excerpts
        Model-->>API: Generated answer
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
      A["Question"] --> B["Retrieve and grade passages"]
      B -->|Evidence accepted| C["Generate answer"]
      B -->|No evidence and retry available| D["Rewrite query"]
      D --> B
      B -->|Retries exhausted without evidence| E["Abstain"]
    end
    subgraph chat["POST /chat · no document access"]
      F["Validate and mask input"] --> G{"Cache hit?"}
      G -->|Yes| H["Return cached response"]
      G -->|No| I["Qwen 3"]
      I -->|Provider failure| J["Llama 3.2"]
      J -->|Failure| K["HTTP 503"]
      I -->|Success| L["Mask output and cache"]
      J -->|Success| L
    end
```

## Run locally

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). Open Ollama or start `ollama serve`. From the repository root, download the models once and install the dependencies.

```sh
ollama pull all-minilm:latest
ollama pull qwen3:8b
uv sync --locked
```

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
node --test tests/browser.test.mjs
uv run ruff check app tests
```

Tests use local embeddings, real Chroma collections and simulated model replies. They require no API key. The standalone helpers in `app/late_chunking.py` and `app/multimodal_rag.py` take precomputed vectors. The in-memory graph utilities in `app/graphrag_intro.py` accept relationship triples. These utilities run independently of the document CLI.
