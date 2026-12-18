"""Rank keyword and semantic candidates independently before combining their ranks."""

import re
from functools import lru_cache
from hashlib import sha256
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Plus


def terms(text):
    return re.findall(r"[\w-]+", text.casefold())


def fuse(rankings, k):
    scores, found = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            key = doc.metadata["key"]
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            found[key] = doc
    return [found[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]


class CachedEncoder(Embeddings):
    def __init__(self, provider):
        self.cached_query = lru_cache(maxsize=256)(provider.embed_query)
        self.provider = provider

    def embed_documents(self, texts):
        return self.provider.embed_documents(texts)

    def embed_query(self, text):
        return self.cached_query(text)


class Index:
    def __init__(self, chunks, embeddings, database_url=None):
        if not chunks:
            raise ValueError(
                "No readable pages. Supply a text PDF, Markdown or TXT file."
            )
        self.originals = {d.metadata["key"]: d for d in chunks}
        chunks = [
            d.model_copy(
                update={"page_content": d.metadata.get("index_text", d.page_content)}
            )
            for d in chunks
        ]
        self.chunks = chunks
        self.bm25 = BM25Plus([terms(d.page_content) or [""] for d in chunks])
        keys = [d.metadata["key"] for d in chunks]
        encoder = CachedEncoder(embeddings)
        if database_url:
            from langchain_postgres import PGVector

            # Scope retrieval to this corpus, including when a file is removed.
            corpus = sha256(
                ("".join(keys) + "".join(d.page_content for d in chunks)).encode()
            ).hexdigest()
            self.store = PGVector(
                embeddings=encoder,
                connection=database_url,
                collection_name="docuquery_" + corpus,
                use_jsonb=True,
            )
            ids = [corpus + key for key in keys]
            existing = {d.id for d in self.store.get_by_ids(ids)}
            missing = [(i, d) for i, d in zip(ids, chunks) if i not in existing]
            if missing:
                self.store.add_documents(
                    [d for _, d in missing], ids=[i for i, _ in missing]
                )
        else:
            self.store = Chroma.from_documents(
                chunks, encoder, ids=keys, collection_name="docs_" + uuid4().hex
            )

    def search(self, query, k=3, source=None):
        criteria = {"source": source} if source else None
        dense = self.store.similarity_search_with_score(query, k=k * 2, filter=criteria)
        scores = self.bm25.get_scores(terms(query))
        lexical = [
            self.chunks[i]
            for i in scores.argsort()[::-1]
            if scores[i] > 0
            and (not source or self.chunks[i].metadata["source"] == source)
        ]
        ranked = fuse([[doc for doc, _ in dense], lexical[: k * 2]], k)
        return [self.originals[d.metadata["key"]] for d in ranked]
