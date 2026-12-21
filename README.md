# Docuquery

**[Open the live workspace](https://skx56.github.io/Docuquery/)**

Upload PDF, Markdown, or text files and ask questions about them. Answers include the passage and page they came from.

The hosted site runs in the browser. Your files stay in that browser session.

## Design

- [High-level design](HLD.md)
- [Low-level design](LLD.md)

## Architecture

Docuquery has two runtimes. The live site answers in the browser. The local app answers through FastAPI, Chroma, BM25, and Ollama.

### System

```mermaid
flowchart TB
  user[User]
  pages[GitHub Pages workspace]
  localUi[Local workspace]
  worker[Browser reader worker]
  api[FastAPI]
  rag[RagEngine]
  ollama[Ollama]
  chroma[Chroma on disk]

  user --> pages
  user --> localUi
  pages --> worker
  localUi --> api
  api --> rag
  rag --> ollama
  rag --> chroma
```

The hosted site is [skx56.github.io/Docuquery](https://skx56.github.io/Docuquery/). Files stay in that browser session. The local app is served at `http://127.0.0.1:8000/`.

### Hosted site

```mermaid
flowchart TB
  file[PDF, Markdown, or text]
  extract[PDF.js or plain text]
  passages[Page passages]
  minilm[MiniLM embeddings]
  bm25[BM25 keyword rank]
  score[Cosine plus BM25 score]
  reader[TinyRoBERTa answer span]
  fallback[Keyword excerpts]
  cite[Answer and citation]

  file --> extract --> passages
  passages --> minilm --> score
  passages --> bm25 --> score
  score --> reader --> cite
  score --> fallback --> cite
```

If the reader worker cannot load, the page falls back to keyword excerpts.

### Local ingest

```mermaid
flowchart TB
  upload[POST /documents/upload]
  save[Save file in documents/]
  load[PyPDF or text load]
  chunk[Chunks of 500 characters, overlap 50]
  embed[Ollama all-minilm]
  chroma[Chroma collection]
  bm25[Rebuild BM25 index]

  upload --> save --> load --> chunk --> embed --> chroma --> bm25
```

PDF pages keep their page numbers. Markdown and text files are stored as page 1.

### Local ask

```mermaid
flowchart TB
  ui[POST /ask/stream]
  limit[Rate limit]
  sec[Injection and PII check]
  cache{Cached answer?}
  retrieve[Hybrid retrieve]
  rewrite[Optional query rewrite]
  llm[Qwen 3 8B]
  out[Output check]
  sse[Stream answer and citations]

  ui --> limit --> sec --> cache
  cache -->|yes| sse
  cache -->|no| retrieve --> rewrite --> llm --> out --> sse
```

The workspace sends only the question, so query rewrite stays off unless a client sets `agentic` to true. A cache hit returns the stored answer and retrieves the sources again.

### Hybrid retrieval

```mermaid
flowchart TB
  query[Question]
  vector[Chroma similarity, top 4]
  lexical[BM25 keywords, top 4]
  rrf[Reciprocal rank fusion]
  top[Top 4 passages]

  query --> vector --> rrf
  query --> lexical --> rrf
  rrf --> top
```

Each ranking adds `1 / (rank + 60)`. The fused list is cut to 4 passages.

### Chat agent

```mermaid
flowchart TB
  chat[POST /chat]
  sec[Security and cache]
  primary[Qwen 3 8B]
  fallback[Llama 3.2 3B]
  error[Error handler]
  reply[Validated reply]

  chat --> sec --> primary
  primary -->|ok| reply
  primary -->|fail| fallback
  fallback -->|ok| reply
  fallback -->|fail| error --> reply
```

`/chat` does not search documents. It is the LangGraph path: primary model, fallback model, then a fixed apology if both fail.

The local workspace lists uploaded sources, but `/ask/stream` searches the whole index. Source checkboxes do not narrow the local query.

## Run the local app

The local app indexes uploaded files with Chroma and BM25, then answers with Qwen 3 through Ollama.

```sh
cp .env.example .env
uv sync
ollama pull qwen3:8b
ollama pull llama3.2:3b
ollama pull all-minilm
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/

## Test

```sh
uv run pytest -q
```
