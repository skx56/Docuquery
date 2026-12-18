import argparse
from pathlib import Path

from .agent import build_graph
from .config import chat_model, encoder, settings
from .indexing import load_pages, split_pages
from .retrieval import Index


def main():
    parser = argparse.ArgumentParser(
        description="Ask a question about a directory of documents"
    )
    parser.add_argument("question")
    parser.add_argument("--directory", type=Path, default=Path("documents"))
    parser.add_argument("--source", help="Only search this relative filename")
    parser.add_argument(
        "--semantic", action="store_true", help="Split at topic changes"
    )
    parser.add_argument(
        "--parent", action="store_true", help="Expand matches to full pages"
    )
    parser.add_argument(
        "--agentic", action="store_true", help="Grade and retry weak matches once"
    )
    parser.add_argument(
        "--postgres", action="store_true", help="Store vectors in PostgreSQL"
    )
    parser.add_argument("--show-context", action="store_true")
    parser.add_argument(
        "--multi", action="store_true", help="Search multiple query phrasings"
    )
    parser.add_argument(
        "--compress", action="store_true", help="Extract matching lines"
    )
    parser.add_argument(
        "--contextual", action="store_true", help="Describe each chunk before indexing"
    )
    args = parser.parse_args()
    if args.postgres and not settings().supabase_database_url:
        parser.error("Set SUPABASE_DATABASE_URL for --postgres")
    pages = list(load_pages(args.directory))
    if not pages:
        parser.error("No text found. Check the directory or use text-based PDFs.")
    embedding = encoder()
    chunks = list(split_pages(pages, embedding if args.semantic else None))
    parents = {(p.metadata["source"], p.metadata["page"]): p for p in pages}
    model = chat_model()
    if args.contextual:
        from .strategies import contextualize

        for chunk in chunks:
            page = parents[chunk.metadata["source"], chunk.metadata["page"]]
            chunk.metadata["index_text"] = contextualize(page, chunk, model)
    index = Index(
        chunks, embedding, settings().supabase_database_url if args.postgres else None
    )
    graph = build_graph(
        index,
        model,
        multi=args.multi,
        extract=args.compress,
        source=args.source,
        agentic=args.agentic,
        parents=parents if args.parent else None,
    )
    result = graph.invoke({"question": args.question})
    if args.show_context:
        print(result["context"])
    print(result["answer"])


if __name__ == "__main__":
    main()
