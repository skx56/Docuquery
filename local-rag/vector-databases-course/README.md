# vector-databases-course

Hybrid search, chunking, Chroma variants, and pgvector/Supabase lessons.

pgvector scripts need `DATABASE_URL` or `SUPABASE_DATABASE_URL`. The other scripts run locally with Ollama or Chroma's default embeddings.

```sh
cd /Users/saksham56/Developer/production-rag
uv run python vector-databases-course/raw_emb.py
uv run python vector-databases-course/hybrid_search/final_production.py
uv run python vector-databases-course/chunking/prod_ready.py
```
