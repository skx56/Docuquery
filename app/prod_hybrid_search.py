"""Fuse BM25 and dense search by rank, preserving distinct passages with identical text."""

import re

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


def terms(text):
    return re.findall(r"[\w-]+", text.casefold())


def hybrid_retrieve(query, retrievers, weights, k=3, rrf_k=60):
    scores, documents = {}, {}
    for retriever, weight in zip(retrievers, weights, strict=True):
        candidates = retriever.invoke(query)
        if isinstance(retriever, BM25Retriever):
            # BM25 also returns zero-score documents when no keywords match.
            words = set(terms(query))
            candidates = [
                d for d in candidates if words.intersection(terms(d.page_content))
            ]
        for rank, doc in enumerate(candidates):
            key = doc.metadata["key"]
            scores[key] = scores.get(key, 0) + weight / (rrf_k + rank)
            documents[key] = doc
    return [documents[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]


class HybridRetriever(BaseRetriever):
    bm25_retriever: BM25Retriever
    vector_retriever: BaseRetriever
    originals: dict[str, Document]
    k: int = 3
    reranking: bool = False
    bm25_weight: float = 0.5

    def _get_relevant_documents(self, query, *, run_manager):
        results = hybrid_retrieve(
            query,
            [self.bm25_retriever, self.vector_retriever],
            [self.bm25_weight, 1 - self.bm25_weight],
            self.k,
        )
        if self.reranking:
            from .rerank import rerank

            results = rerank(query, results)
        # Never present generated contextual prefixes as quoted evidence.
        return [self.originals[doc.metadata["key"]] for doc in results]


def create_hybrid_retriever(
    vectorstore, chunks, originals, source=None, k=3, reranking=False
):
    scoped = [d for d in chunks if not source or d.metadata["source"] == source]
    if not scoped:
        raise ValueError("No matching source in the document directory")
    bm25 = BM25Retriever.from_documents(scoped, preprocess_func=terms, k=k)
    search_kwargs = {"k": k}
    if source:
        search_kwargs["filter"] = {"source": source}
    return HybridRetriever(
        reranking=reranking,
        bm25_retriever=bm25,
        vector_retriever=vectorstore.as_retriever(search_kwargs=search_kwargs),
        originals=originals,
        k=k,
    )
