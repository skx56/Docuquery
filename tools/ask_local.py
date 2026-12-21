"""Run the prepared five-node graph against a directory of your own documents."""

import argparse
import runpy
from pathlib import Path

from app.config import encoder
from app.document_loaders import lazy_loader
from app.text_splitters import document_splitter
from app.vector_stores import create_vectorstore


def ask(directory, question):
    script = Path("examples_local/advanced/04_agentic_rag.py")
    if not script.is_file():
        raise FileNotFoundError(
            "Prepare the local scripts with tools/prepare_examples.py first."
        )
    build_graph = runpy.run_path(str(script))["build_agentic_rag_graph"]
    pages = list(lazy_loader(directory))
    if not pages:
        raise ValueError("No readable PDF, TXT or Markdown files")
    store = create_vectorstore(document_splitter(pages), encoder())
    try:
        return build_graph().invoke(
            {
                "query": question,
                "rewritten_query": "",
                "documents": [],
                "generation": "",
                "relevance_score": 0.0,
                "retry_count": 0,
                "max_retries": 2,
                "_vectorstore": store,
            }
        )["generation"]
    finally:
        store.delete_collection()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("question")
    args = parser.parse_args()
    print(ask(args.directory, args.question))
