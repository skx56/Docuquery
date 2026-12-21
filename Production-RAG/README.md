# Production RAG recording workspace

These are separate Python projects shown in the [recording](https://youtu.be/mHxLXzYjQRE). The general chat API does not automatically search uploaded documents. The RAG scripts have their own inputs. Run each script from its project directory. Some files select a single demonstration in their final main block.

## Setup

Install uv. From this folder, prepare the isolated environments with

```sh
for folder in langc-course vector-databases-course production-api fcc-production-rag; do
  (cd "$folder" && uv sync --frozen) || exit 1
done
```

## Start without credentials

```sh
(cd langc-course && uv run --frozen python document_loaders.py)
(cd langc-course && uv run --frozen python text_splitters.py)
(cd vector-databases-course && uv run --frozen python ../chroma-db/app.py)
(cd production-api && uv run --frozen python -m pytest -q tests)
```

The first Chroma run downloads its default embedding model. The PDF is in langc-course/docs.

## File map

| Video section | Folder and entry points |
| --- | --- |
| Setup and indexing | langc-course/main.py, document_loaders.py, text_splitters.py |
| Embeddings and Chroma | vector-databases-course/raw_emb.py, chroma-db/app.py, langc-course/embeddings_deep.py and vector_stores.py |
| Retrieval and debugging | langc-course/rag_pipeline.py and advanced_rag.py |
| Hybrid search | vector-databases-course/hybrid_search/prod_hybrid_search.py and final_production.py |
| Optimization | langc-course/cost_optimization.py, langsmith_setup.py and monitoring.py, vector-databases-course/chunking |
| Database | vector-databases-course/pg_vector_section/6-supabase |
| API and security | production-api/app, tests, Dockerfile, docker-compose.yml and render.yml |
| Advanced topics | fcc-production-rag/01 through 06, in order |

## Credentials and compatibility

No credentials are configured. Keep real credentials out of version control. The original API requires a provider key even during import. The setup example also calls Anthropic. The LangSmith setup script enables tracing explicitly. The database examples may write data. Review scripts before running with credentials.

Once configured, start the API from production-api with `uv run --frozen uvicorn app.main:app --port 8098`. Open http://127.0.0.1:8098/docs for the API interface. Run `uv run --frozen python run_hybrid.py` from vector-databases-course for the modern LangChain import shim. Direct execution of final_production.py uses the original obsolete langchain.schema import.

## Provenance

Paulo Dichone's [core](https://github.com/pdichone/production-course-main-code), [vectors](https://github.com/pdichone/vector-databases-course), [API](https://github.com/pdichone/lang-production-api) and [advanced](https://github.com/pdichone/fcc-production-rag-part-6) repositories supply the files listed in sources.json. It records the Git revision and SHA-256 for each. The standalone chroma-db/app.py was reconstructed from the recording around 1h11m–1h17m. The repository variant remains in vector-databases-course/app.py. The wrapper, templates, manifest and these instructions are additions.

The recording was sampled at 15-second intervals with additional targeted frames. The snapshots preserve original defaults and may differ from transient edits, commented demo choices or versions shown in the video. The multimodal example includes illustrative code. A live vision service is not included.
