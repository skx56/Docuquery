from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.storage import InMemoryStore
from langchain_core.prompts import PromptTemplate

from .text_splitters import recursive_splitter


def parent_document_retriever(vectorstore, pages, source=None):
    # Children already carry their parent IDs from create_kb().
    store = InMemoryStore()
    store.mset([(page.metadata["doc_id"], page) for page in pages])
    search_kwargs = {"k": 3}
    if source:
        search_kwargs["filter"] = {"source": source}
    return ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=recursive_splitter(),
        search_kwargs=search_kwargs,
    )


def multi_query_retriever(retriever, llm):
    prompt = PromptTemplate.from_template(
        "Write two alternative search queries for this question. Preserve identifiers. "
        "Return one query per line without commentary. Question: {question}"
    )
    return MultiQueryRetriever.from_llm(
        retriever=retriever, llm=llm, prompt=prompt, include_original=True
    )


class VerbatimExtractor(LLMChainExtractor):
    """Only allow extracted lines that actually appear in their source."""

    def compress_documents(self, documents, query, callbacks=None):
        selected = super().compress_documents(documents, query, callbacks=callbacks)
        originals = {d.metadata["key"]: d.page_content for d in documents}
        for doc in selected:
            original = originals[doc.metadata["key"]]
            doc.page_content = "\n".join(
                line
                for line in doc.page_content.splitlines()
                if line.strip() and line.strip() in original
            )
        return [doc for doc in selected if doc.page_content]


def contextual_compression(retriever, llm):
    compressor = VerbatimExtractor.from_llm(llm)
    return ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=retriever
    )
