"""Hybrid retriever: Chroma vectors plus BM25, fused with reciprocal rank."""

from __future__ import annotations

import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    def __init__(self, vectorstore, documents: list[Document], k: int = 4):
        self.vectorstore = vectorstore
        self.documents = documents
        self.k = k
        corpus = [tokenize(doc.page_content) or ["_"] for doc in documents]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def invoke(self, query: str) -> list[Document]:
        if not self.documents:
            return []

        vector_hits = self.vectorstore.similarity_search(query, k=min(self.k, len(self.documents)))
        lexical_hits = self._bm25_search(query)
        return reciprocal_rank_fusion([vector_hits, lexical_hits], k=self.k)

    def _bm25_search(self, query: str) -> list[Document]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query) or ["_"])
        ranked = sorted(
            zip(self.documents, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [doc for doc, score in ranked[: self.k] if score > 0]


def reciprocal_rank_fusion(
    rankings: list[list[Document]],
    k: int = 4,
    rrf_k: int = 60,
) -> list[Document]:
    scores: dict[str, float] = {}
    chosen: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            key = f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|{doc.page_content}"
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + rrf_k)
            chosen[key] = doc
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [chosen[key] for key in ordered[:k]]
