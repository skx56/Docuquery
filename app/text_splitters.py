import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter


def recursive_splitter(chunk_size=500, chunk_overlap=50):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )


def document_splitter(documents, semantic_encoder=None):
    splitter = recursive_splitter()
    if semantic_encoder is not None:
        from .semantic_chunking import smart_chunker

        documents = smart_chunker(documents, semantic_encoder)

    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = i
        content = f"{chunk.metadata}:{chunk.page_content}"
        chunk.metadata["key"] = hashlib.sha256(content.encode()).hexdigest()
    return chunks
