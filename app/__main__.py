import argparse
from pathlib import Path

from .agentic_rag import build_agentic_rag_graph
from .config import chat_model, encoder, get_settings
from .document_loaders import lazy_loader
from .rag_pipeline import build_rag_chain, create_kb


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
        "--parent", action="store_true", help="Expand matches to parent sections"
    )
    parser.add_argument(
        "--agentic",
        action="store_true",
        help="Grade and retry weak matches up to twice",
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
    if args.postgres and not get_settings().supabase_database_url:
        parser.error("Set SUPABASE_DATABASE_URL for --postgres")
    pages = list(lazy_loader(args.directory))
    if not pages:
        parser.error("No text found. Check the directory or use text-based PDFs.")
    if args.source and not any(d.metadata["source"] == args.source for d in pages):
        parser.error("No matching source in the document directory")
    llm = chat_model()
    retriever = create_kb(
        pages,
        encoder(),
        llm,
        source=args.source,
        database_url=get_settings().supabase_database_url if args.postgres else None,
        reranking=True,
        parent=args.parent,
        multi=args.multi,
        semantic=args.semantic,
        contextual=args.contextual,
        compress=args.compress,
    )
    if args.agentic:
        graph = build_agentic_rag_graph(retriever, llm)
        result = graph.invoke({"query": args.question, "max_retries": 2})
        answer = result["generation"]
    else:
        rag_chain = build_rag_chain(retriever, llm)
        result = rag_chain.invoke(args.question)
        answer = result["answer"]
    if args.show_context:
        print(result["context"])
    print(answer)


if __name__ == "__main__":
    main()
