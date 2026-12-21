# Docuquery

**[Open the live workspace](https://skx56.github.io/Docuquery/)**

Upload PDF, Markdown, or text files and ask questions about them. Answers include the passage and page they came from.

The hosted site runs in the browser. Your files stay in that browser session.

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
