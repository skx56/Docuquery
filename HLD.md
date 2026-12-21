# Docuquery high-level design

Docuquery is a document question-answering system. A person uploads PDF, Markdown, or text files, asks a question, and receives an answer with the passage and page that support it.

The product has two runtimes that share the same workspace idea and different execution models.

| Runtime | Where it runs | Where files live | How the answer is produced |
| --- | --- | --- | --- |
| Hosted workspace | [GitHub Pages](https://skx56.github.io/Docuquery/) | Browser memory for the current session | MiniLM similarity, BM25, and TinyRoBERTa extract a span from the uploaded text |
| Local workspace | FastAPI on the user's machine | `documents/` and `data/chroma` | Hybrid retrieval over Chroma and BM25, then Qwen 3 through Ollama |

## Goals

- Accept only PDF, Markdown, and text files.
- Start with no sample documents. Only uploaded files are searchable.
- Return citations that point back to a source name and page.
- Keep the hosted site usable without a Docuquery server.
- Keep the local app able to run with local models.

## System context

```mermaid
flowchart LR
  user[User]
  pages[Hosted workspace]
  local[Local workspace]
  cdn[CDN models and PDF.js]
  api[FastAPI]
  ollama[Ollama]
  disk[Local disk]

  user --> pages
  user --> local
  pages --> cdn
  local --> api
  api --> ollama
  api --> disk
```

The hosted workspace loads PDF.js and Transformers.js from a CDN. Document text stays in the browser. The local workspace sends uploads and questions to FastAPI. FastAPI calls Ollama for embeddings and answers, and stores the index on disk.

## Major components

### Hosted workspace

- `docs/index.html` and `docs/assets/workspace.css` render the workspace.
- `docs/assets/workspace.js` reads files, tracks selected sources, and shows progress, answers, and citations.
- `docs/assets/search.js` splits pages into passages and ranks them with BM25.
- `docs/assets/reader.js` runs in a worker. It embeds passages with MiniLM, ranks them, and extracts an answer span with TinyRoBERTa.

### Local workspace

- `static/` is the same style of workspace, served by FastAPI.
- `app/main.py` exposes upload, document list, ask, streaming ask, chat, health, metrics, and cache stats.
- `app/ingest.py` loads files and splits them into chunks.
- `app/rag.py` owns the Chroma index and the answer prompt.
- `app/retriever.py` combines vector search and BM25 with reciprocal rank fusion.
- `app/llm.py` creates the Ollama or OpenAI chat model.
- `app/security.py`, `app/cache.py`, and `app/monitoring.py` sit on the request path.
- `app/agent.py` is the LangGraph chat path. It does not search documents.

## Data

| Store | Runtime | Contents | Lifetime |
| --- | --- | --- | --- |
| Browser memory | Hosted | File names, page text, selection state | Current page session |
| `documents/` | Local | Uploaded source files | Until the files are removed from disk |
| `data/chroma` | Local | Chunk text, metadata, and embeddings | Persisted across restarts |
| Process memory | Local | BM25 index, answer cache, metrics | Current server process |

## Request paths

### Hosted ask

1. The user selects one or more uploaded files.
2. The page splits the selected pages into passages.
3. The reader worker embeds the passages and the question.
4. Passages are ranked by cosine similarity plus a BM25 score.
5. TinyRoBERTa tries to extract an answer span from the top passages.
6. If the worker fails, the page falls back to keyword excerpts.
7. The UI shows the answer and the cited passage.

### Local upload

1. The browser posts a file to `/documents/upload`.
2. FastAPI rejects files that are empty, larger than 10 MB, or not PDF, Markdown, or text.
3. The file is written to `documents/`.
4. The file is loaded, chunked, embedded, and added to Chroma.
5. The in-memory chunk list and BM25 index are rebuilt.

### Local ask

1. The browser posts the question to `/ask/stream`.
2. FastAPI applies the rate limit, then the security check.
3. A cache hit returns the stored answer and retrieves sources again.
4. A cache miss runs hybrid retrieval, optionally rewrites the query, and asks Qwen 3 to answer from the retrieved passages.
5. The answer is checked, cached, and streamed back with citations.

## External dependencies

| Dependency | Used by | Role |
| --- | --- | --- |
| GitHub Pages | Hosted workspace | Serves the static site from `docs/` |
| jsDelivr | Hosted workspace | PDF.js and Transformers.js |
| Hugging Face models | Hosted workspace | `Xenova/all-MiniLM-L6-v2` and `onnx-community/tinyroberta-squad2-ONNX` |
| Ollama | Local workspace | `all-minilm`, `qwen3:8b`, and `llama3.2:3b` |
| OpenAI | Local workspace, optional | Used only when `LLM_PROVIDER=openai` and an API key is set |

## Quality attributes

- **Privacy.** The hosted site does not send document text to a Docuquery server. The local site sends text only to the local FastAPI process and the configured model provider.
- **Traceability.** Answers include source name, page, and passage text.
- **Safety.** Local questions pass through injection screening, PII masking, and output checks.
- **Repeat questions.** Local answers are cached in memory for 300 seconds by default.
- **Observability.** The local app writes JSON logs and exposes `/health`, `/metrics`, and `/cache/stats`.

## Constraints and current limits

- Image-only PDFs produce no text and cannot be searched.
- Hosted PDFs are limited to 10 MB and 200 pages.
- Local uploads are limited to 10 MB.
- Local retrieval returns 4 passages by default.
- The local workspace lists sources, but `/ask/stream` searches the whole index. Source checkboxes do not narrow the local query.
- Query rewrite runs only when a client sets `agentic` to true. The workspace currently sends only the question.
- `/chat` is a general chat endpoint. It does not use the document index.
- The hosted reader accepts questions up to 300 characters for span extraction.

## Deployment

- Hosted: GitHub Pages publishes `docs/` from `main`.
- Local: `uv run uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- Container: the Dockerfile builds the FastAPI app. Ollama is expected at `host.docker.internal:11434` when the process is in a container.

The low-level design is in [LLD.md](LLD.md).
