"""Production chunking: semantic splits first, recursive fallback if needed."""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = OllamaEmbeddings(model="all-minilm:latest")


def _recursive_fallback(text: str, chunk_size: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=50,
    )
    return splitter.split_text(text)


def smart_chunker(
    text: str,
    use_semantic: bool = True,
    fallback_chunk_size: int = 500,
) -> list[str]:
    if use_semantic:
        try:
            chunker = SemanticChunker(
                embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=90,
            )
            chunks = [chunk for chunk in chunker.split_text(text) if chunk.strip()]
            max_chunk_size = 2000
            if any(len(chunk) > max_chunk_size for chunk in chunks):
                return _recursive_fallback(text, fallback_chunk_size)
            return chunks
        except Exception as exc:
            print(f"Semantic chunking failed: {exc}, using fallback")
            return _recursive_fallback(text, fallback_chunk_size)
    return _recursive_fallback(text, fallback_chunk_size)


document = """
Authentication uses OAuth2. Request a token from /oauth/token.
Rate limits allow 100 requests per minute on the free tier.
Invoices are generated on the first business day of each month.
"""

chunks = smart_chunker(document, use_semantic=True)
print(f"Created {len(chunks)} semantic chunks")
for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- chunk {index} ---\n{chunk.strip()}")
