"""Compare full-document and retrieved prompts on the same local model."""

from pathlib import Path
from time import perf_counter

from langchain_core.prompts import ChatPromptTemplate

from .config import chat_model, encoder
from .document_loaders import lazy_loader
from .rag_pipeline import create_kb, format_docs


def compare_latency(question, pages, retriever, llm):
    prompt = ChatPromptTemplate.from_template(
        "Use only this context to answer the question.\n{context}\nQuestion: {question}"
    )
    chain = prompt | llm
    for method in ("long_context", "rag"):
        start = perf_counter()
        docs = pages if method == "long_context" else retriever.invoke(question)
        context = format_docs(docs, limit=None)
        if len(context.encode()) > 7000:
            raise ValueError("Choose a smaller sample for the full-context benchmark.")
        result = chain.invoke({"context": context, "question": question})
        yield {
            "method": method,
            "seconds": perf_counter() - start,
            "usage": result.usage_metadata,
            "answer": result.text,
        }


if __name__ == "__main__":
    documents = list(lazy_loader(Path("documents")))
    model = chat_model()
    index = create_kb(documents, encoder(), model)
    for measurement in compare_latency(
        "What is the return window?", documents, index, model
    ):
        print(measurement)
