from langchain_experimental.text_splitter import SemanticChunker


def smart_chunker(documents, embeddings):
    semantic_chunker = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=90,
    )
    blocks = []
    for doc in documents:
        parts = semantic_chunker.split_documents([doc])
        if not parts or any(len(part.page_content) > 2000 for part in parts):
            blocks.append(doc)
        else:
            blocks.extend(parts)
    return blocks
