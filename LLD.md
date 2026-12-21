# Docuquery low-level design

This document describes the modules, contracts, and algorithms behind the high-level design in [HLD.md](HLD.md).

## Repository layout

| Path | Role |
| --- | --- |
| `docs/` | Hosted workspace published by GitHub Pages |
| `static/` | Local workspace served by FastAPI |
| `app/` | FastAPI application and RAG engine |
| `documents/` | Local upload directory |
| `data/chroma` | Local vector index, created at runtime |
| `tests/` | API, retrieval, cache, and security tests |

## Hosted workspace

### File intake

`workspace.js` accepts `.pdf`, `.md`, and `.txt` files up to 10 MB.

- Markdown and text files become one page with `page: 1`.
- PDFs are read with PDF.js 5.4.624. Each page keeps its page number. Empty pages are dropped. PDFs over 200 pages are rejected.
- A file with no readable text is rejected.
- Each source is stored as `{ source, pages, selected }`. New files are selected by default.

### Passage split

`search.js` turns each page into passages:

- Headings flush the current buffer once it is at least 180 characters.
- Sentences are packed until a passage would exceed 500 characters.
- A sentence longer than 500 characters is split on a nearby space.
- Each passage keeps `source`, `page`, and `text`.

### Ranking

The reader worker embeds passages with `Xenova/all-MiniLM-L6-v2`, mean-pooled and normalized. Cosine similarity is the dot product of the normalized vectors.

BM25 uses the tokenizer and scoring in `rank()`:

- Query terms drop a small stop-word list.
- Lexical scores are normalized by the best score in the current candidate set.
- Final score is `cosine + 0.28 * lexical`.

Candidates are kept when they have a lexical hit or cosine similarity of at least 0.18. The hosted ask path keeps the top 3.

### Answer extraction

If extraction is enabled and the question is at most 300 characters, the worker loads `onnx-community/tinyroberta-squad2-ONNX` and scores each candidate passage. A span is accepted only when its margin is above 2 and the span text occurs in the passage. For `who` questions, the worker also checks that the surrounding claim is similar enough to the asked relation.

The worker returns either:

- `{ refs: [best.doc], answer }` when a span is accepted
- `{ refs }` when passages were found but no span was accepted
- `{ refs, degraded: true }` when the reader model fails
- `{ failed: true }` when retrieval itself fails

`workspace.js` then:

1. Uses the extracted answer when one is returned.
2. Falls back to `search()` keyword excerpts if the worker throws.
3. If no answer span exists, joins the cited passage text.
4. If nothing matches, says it could not find the answer in the uploaded documents.

Keyword fallback uses `search()`: overview questions return highlight passages; other questions keep the top 3 passages with a positive lexical score.

The worker timeout in the hosted UI is 60 seconds.

## Local application startup

On startup, FastAPI creates:

- `SecurityPipeline`
- `ResponseCache` with `CACHE_TTL_SECONDS`
- `MetricsCollector`
- `ProductionAgent`
- `RagEngine`

`RagEngine` opens Chroma at `CHROMA_DIR`, loads stored chunks, and builds `HybridRetriever`. If the index is empty, it ingests `DOCUMENTS_DIR`.

## Local ingest

### Load

`load_file()` supports `.pdf`, `.md`, and `.txt`.

- PDF: `PdfReader` extracts each page. Page numbers start at 1. Empty pages are skipped.
- Markdown and text: the whole file is one document with `page: 1`.
- Metadata is `{ source: filename, page }`.

### Chunk

`RecursiveCharacterTextSplitter` uses `chunk_size=500` and `chunk_overlap=50`. Chunk metadata is copied from the parent page.

### Store

Each chunk id is the SHA-256 of `source|page|text`. Chunks are added to the Chroma collection `production_documents`. The engine then reloads every stored chunk and rebuilds BM25.

Upload rules in `POST /documents/upload`:

- Filename is reduced to its basename.
- Suffix must be `.pdf`, `.md`, or `.txt`.
- Empty files are rejected.
- Files larger than 10 MB are rejected.
- The file is written to `DOCUMENTS_DIR` and ingested immediately.

## Hybrid retrieval

`HybridRetriever.invoke(query)`:

1. If there are no chunks, return an empty list.
2. Ask Chroma for `min(k, chunk_count)` similar chunks. Default `k` is 4.
3. Score the same chunks with BM25. Keep the top `k` chunks with score greater than 0.
4. Fuse the two rankings with reciprocal rank fusion.

BM25 tokenization is lowercase `[a-z0-9_]+`.

Reciprocal rank fusion keys a chunk by `source|page|text`. For each ranking, a chunk at zero-based rank `r` receives `1 / (r + 60)`. Scores are summed, sorted, and cut to `k`.

## Local answer generation

`RagEngine.ask(question, agentic=False)`:

1. Retrieve passages for the question.
2. If `agentic` is true and the first retrieval looks weak, rewrite the question and retrieve again.
3. A retrieval is weak when there are no matches, or when no question token longer than 3 characters appears in the retrieved text.
4. The rewrite prompt asks the chat model for a short search query. If the rewrite fails, the original question is kept.
5. If retrieval is still empty, return `I don't have enough information in the indexed documents to answer that.`
6. Otherwise build a prompt that includes each passage as `[source p.page]` plus the passage text, and instruct the model to answer only from that context.
7. Return the answer, the retrieved sources, the model name, and any rewritten query.

The local answer model is `PRIMARY_MODEL`, default `qwen3:8b`. Qwen 3 is called with reasoning disabled. Temperature is 0. Context window is 8192 tokens. Generation is capped at 512 tokens.

If `LLM_PROVIDER=openai` and `OPENAI_API_KEY` is set, chat uses OpenAI and embeddings use `text-embedding-3-small`. Otherwise embeddings use Ollama `EMBEDDING_MODEL`, default `all-minilm:latest`.

## Local ask endpoints

### `POST /ask`

Body: `{ question, thread_id?, agentic? }`

- `question` length is 1 to 4000 characters.
- `agentic` defaults to false.
- Rate limit defaults to 20 requests per minute per client address.
- Input security can reject the request with HTTP 400.
- Cache key is `ask::{cleaned_question}::agentic={true|false}`.
- On a miss, the engine answers, the output is validated, and the answer text is cached.
- The response includes answer, sources, model, cache flag, timing, rewritten query, and security notes.

### `POST /ask/stream`

The local workspace uses this endpoint and sends only `{ question }`.

The response is `text/event-stream`. Events are JSON objects with `stage`, `message`, `progress`, and sometimes `result`.

| Stage | Meaning |
| --- | --- |
| `check` | Security check started |
| `cache` | Cached answer found |
| `search` | Retrieval started |
| `rewrite` | Agentic rewrite started |
| `rank` | Retrieval finished |
| `generate` | Model is writing the answer |
| `done` | Work finished |
| `result` | Final payload |
| `error` | Blocked question or failed search |

The search runs on a background thread. Progress events are queued and yielded as they arrive.

## Chat path

`POST /chat` is separate from document search.

1. Validate `message`, length 1 to 10000.
2. Run the input security check.
3. Return a cached reply when the cleaned message is already stored.
4. Otherwise invoke the LangGraph agent.
5. Validate the output, cache it, and return the reply.

LangGraph states:

```mermaid
flowchart LR
  startNode[START] --> process[Qwen 3 8B]
  process -->|success| endNode[END]
  process -->|failure and retries left| fallback[Llama 3.2 3B]
  process -->|failure and no retries left| errorNode[Error handler]
  fallback -->|success| endNode
  fallback -->|failure| errorNode
  errorNode --> endNode
```

`MAX_RETRIES` defaults to 3. The retry count increases when the primary model fails. After that, one fallback call is made. If fallback also fails, the agent returns a fixed apology and `/chat` responds with HTTP 503.

## Security pipeline

Input:

1. Reject the text if it matches an injection pattern such as "ignore previous instructions" or "reveal your system prompt".
2. Strip long dash or equals runs, and split `{{` / `}}`.
3. Mask emails, phone numbers, SSNs, and card-like numbers.

Output:

1. Mask the same PII patterns.
2. Replace the whole answer if it matches a harmful pattern such as a revealed password or API key assignment.

## Cache

`ResponseCache` stores answer text in a process dictionary.

- Key: SHA-256 of the lowercased, stripped cache key string.
- Value: response text, timestamp, and original query.
- TTL: 300 seconds by default.
- Expired entries are deleted on read.
- `/cache/stats` reports hits, misses, hit rate, and entry count.

The cache is lost when the process restarts.

## Local workspace client

`static/app.js`:

- Loads `/documents` on startup and after upload.
- Uploads files one by one to `/documents/upload`.
- Asks questions through `/ask/stream`.
- Renders progress from server-sent events.
- Shows the final answer and citation passages.

The source list includes checkboxes, and the page counts selected sources. The ask request does not send the selected source names, so the server searches every indexed chunk.

## Configuration

| Setting | Default | Effect |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | Chat and embedding provider |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local model server |
| `PRIMARY_MODEL` | `qwen3:8b` | Answer model |
| `FALLBACK_MODEL` | `llama3.2:3b` | Chat fallback model |
| `EMBEDDING_MODEL` | `all-minilm:latest` | Local embedding model |
| `CHROMA_DIR` | `./data/chroma` | Vector index path |
| `DOCUMENTS_DIR` | `./documents` | Upload path |
| `RETRIEVAL_K` | `4` | Passages kept after fusion |
| `RATE_LIMIT` | `20/minute` | Ask and chat limit |
| `CACHE_TTL_SECONDS` | `300` | Answer cache lifetime |
| `MAX_RETRIES` | `3` | Primary-model retries before fallback |

## Other local endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Local workspace |
| `GET /documents` | Indexed sources and chunk counts |
| `POST /ingest` | Reindex `DOCUMENTS_DIR` |
| `GET /health` | Process readiness |
| `GET /metrics` | Request counts, errors, latency, cache hit rate |
| `GET /cache/stats` | Cache counters |
| `GET /docs` | FastAPI OpenAPI UI |

## Failure behavior

- Hosted file errors stay in the upload status line.
- Hosted reader failure falls back to keyword excerpts.
- Local upload errors return the API `detail` message.
- Local blocked questions return HTTP 400 on `/ask` and an `error` event on `/ask/stream`.
- Local search exceptions on `/ask/stream` become `The search could not be completed.`
- Empty local retrieval returns the insufficient-information answer and no sources.
