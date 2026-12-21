"""Materialize selected examples from four local Git checkouts for offline inference."""

import argparse
import re
import subprocess
from pathlib import Path

# Pin the snapshots so later provider migrations cannot change local runs.
REVISIONS = {
    "core": "9933fe78aba0cba40812856d9baeb0640cad70ca",
    "vectors": "ac06c80f08d0ee4b26faec43eccd853ab549c2bf",
    "api": "cc7710b6793de5a4892b27e8c2caa18c1476bae2",
    "advanced": "294c8ef829e07717ef91d1e119c3d9de7c6a7fb7",
}
FILES = {
    "core": [
        "docs/langchain_demo.pdf",
        "document_loaders.py",
        "text_splitters.py",
        "embeddings_deep.py",
        "vector_stores.py",
        "rag_pipeline.py",
        "advanced_rag.py",
        "langsmith_setup.py",
        "cost_optimization.py",
        "monitoring.py",
    ],
    "vectors": [
        "hybrid_search/prod_hybrid_search.py",
        "chunking/semantic_chunking.py",
        "pg_vector_section/6-supabase/01_supabase_connection.py",
        "pg_vector_section/6-supabase/02_connection_pooling.py",
        "pg_vector_section/6-supabase/03_production_example.py",
    ],
    "api": [
        "app/__init__.py",
        "app/agent.py",
        "app/cache.py",
        "app/config.py",
        "app/main.py",
        "app/models.py",
        "app/monitoring.py",
        "app/security.py",
        "tests/__init__.py",
        "tests/test_security.py",
        "tests/test_cache.py",
    ],
    "advanced": [
        "01_long_context_vs_rag.py",
        "02_contextual_retrieval.py",
        "03_late_chunking.py",
        "04_agentic_rag.py",
        "05_graphrag_intro.py",
        "06_multimodal_rag.py",
    ],
}


def adapt(path, code):
    code = re.sub(
        r"from langchain_openai(?:\.embeddings)? import ",
        "from langchain_ollama import ",
        code,
    )
    code = code.replace("from langchain.chat_models import init_chat_model\n", "")
    code = code.replace("init_chat_model(", "ChatOllama(")
    code = code.replace("OpenAIEmbeddings", "OllamaEmbeddings").replace(
        "ChatOpenAI", "ChatOllama"
    )
    code = code.replace("text-embedding-3-small", "all-minilm:latest")
    if path == "app/config.py":
        code = code.replace("    openai_api_key: str\n", "")
        code = code.replace(
            'fallback_model: str = "gpt-4o-mini"', 'fallback_model: str = "llama3.2:3b"'
        )
        code = code.replace(
            "langchain_tracing_v2: bool = True", "langchain_tracing_v2: bool = False"
        )
    if path == "app/agent.py":
        code = re.sub(
            r"            timeout=30,.*?api_key=settings.openai_api_key,",
            '            client_kwargs={"timeout": 180, "trust_env": False},',
            code,
            flags=re.DOTALL,
        )
    if path == "embeddings_deep.py":
        code = code.replace("from ollama import embeddings\n", "").replace(
            "= embeddings.embed_", "= embeddings_model.embed_"
        )
    if path == "langsmith_setup.py":
        code = code.replace(
            'os.environ["LANGSMITH_TRACING"] = "true"',
            'os.environ.setdefault("LANGSMITH_TRACING", "false")',
        )
    if path.endswith("02_connection_pooling.py"):
        code = code.replace(
            "from openai import OpenAI", "from langchain_ollama import OllamaEmbeddings"
        )
        code = code.replace(
            "client = OpenAI()", 'client = OllamaEmbeddings(model="all-minilm:latest")'
        )
        code = re.sub(
            r"response = client.embeddings.create\(.*?query_embedding = response.data\[0\].embedding",
            'query_embedding = client.embed_query("test query")',
            code,
            flags=re.DOTALL,
        )
    if path == "04_agentic_rag.py":
        # LangGraph drops initial values missing from the declared state.
        code = code.replace(
            "    max_retries: int\n", "    max_retries: int\n    _vectorstore: Chroma\n"
        )
    if path == "06_multimodal_rag.py":
        # The original prints this optional vision example as a string.
        code = code.replace("from openai import OpenAI", "from ollama import Client")
        code = code.replace("client = OpenAI()", "client = Client()")
        code = re.sub(
            r"response = client.chat.completions.create\(.*?return response.choices\[0\].message.content",
            """response = client.chat(
            model="gemma3:4b",
            messages=[{"role": "user", "content": query,
                       "images": [item["image_url"]["url"].split(",", 1)[1] for item in image_contents]}]
        )
        return response.message.content""",
            code,
            flags=re.DOTALL,
        )
    small = "llama3.2:3b" if path == "cost_optimization.py" else "qwen3:8b"
    code = re.sub(
        r'"gpt-[^"]+"', lambda m: f'"{small}"' if "mini" in m[0] else '"qwen3:8b"', code
    )
    code = code.replace("ChatOllama()", 'ChatOllama(model="qwen3:8b")')
    code = code.replace(
        'ChatOllama(model="qwen3:8b"', 'ChatOllama(reasoning=False, model="qwen3:8b"'
    )
    if path == "app/agent.py":
        code = code.replace(
            "model=settings.primary_model,",
            "model=settings.primary_model, reasoning=False,",
        )
    compile(code, path, "exec")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in FILES:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    output = Path("examples_local")
    if output.exists():
        parser.error("Move examples_local aside first to preserve local edits.")
    files = {}
    for name, paths in FILES.items():
        for path in paths:
            data = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(getattr(args, name)),
                    "show",
                    f"{REVISIONS[name]}:{path}",
                ]
            )
            if path.endswith(".py"):
                data = adapt(path, data.decode()).encode()
            files[output / name / path] = data
    for target, data in files.items():
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    print(f"Prepared {len(files)} files in {output}")


if __name__ == "__main__":
    main()
