"""Ask the indexed documents from the command line."""

import argparse

from app.rag import RagEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the local RAG index")
    parser.add_argument("question", help="Question to ask the indexed documents")
    parser.add_argument("--agentic", action="store_true", help="Retry with a rewritten query")
    parser.add_argument("--reindex", action="store_true", help="Ingest the documents folder first")
    args = parser.parse_args()

    engine = RagEngine()
    if args.reindex or engine.chunk_count == 0:
        engine.ensure_seeded()
        if args.reindex:
            engine.ingest_directory(engine.settings.documents_dir)

    result = engine.ask(args.question, agentic=args.agentic)
    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(f"- {source['source']} p.{source['page']}: {source['content'][:140]}")


if __name__ == "__main__":
    main()
