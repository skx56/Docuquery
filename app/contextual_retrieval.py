from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate


def add_contextual_prefix(
    chunk: str, full_document: str, document_title: str, llm: BaseChatModel
) -> str:
    """
    Use LLM to generate a contextual prefix for a chunk.

    This is the core of Contextual Retrieval:
    - Give the LLM the full document and the specific chunk
    - Ask it to write a brief context that situates the chunk
    - Prepend this context to the chunk before embedding
    """

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert at adding context to document chunks.

Given a document and a specific chunk from that document, write a SHORT
context (1-2 sentences) that helps situate the chunk within the document.

The context should include:
- The document title/source if relevant
- Key entities mentioned earlier in the document
- Any important context that helps understand this chunk

Keep it brief - just enough to disambiguate the chunk.
Output ONLY the contextual prefix, nothing else.""",
            ),
            (
                "human",
                """Document Title: {title}

Full Document:
{document}

Chunk to contextualize:
{chunk}

Write a brief contextual prefix for this chunk:""",
            ),
        ]
    )

    chain = prompt | llm
    response = chain.invoke(
        {"title": document_title, "document": full_document, "chunk": chunk}
    )

    return response.text.strip()


def create_contextual_chunks(chunks, pages, llm):
    for chunk in chunks:
        source = chunk.metadata["source"]
        page = pages[source, chunk.metadata["page"]]
        prefix = add_contextual_prefix(
            chunk.page_content, page.page_content, source, llm
        )
        chunk.metadata["index_text"] = prefix + "\n" + chunk.page_content
    return chunks
