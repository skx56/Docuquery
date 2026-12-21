"""Production-style hybrid retriever using weighted reciprocal rank fusion."""

from typing import List

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


class HybridRetriever:
    def __init__(self, documents: List[Document], bm25_weight: float = 0.5, k: int = 4):
        self.documents = documents
        self.bm25_weight = bm25_weight
        self.vector_weight = 1.0 - bm25_weight
        self.k = k
        self.bm25 = BM25Retriever.from_documents(documents)
        self.bm25.k = k
        embeddings = OllamaEmbeddings(model="all-minilm:latest")
        store = Chroma.from_documents(documents, embeddings)
        self.vector = store.as_retriever(search_kwargs={"k": k})

    def add_documents(self, documents: List[Document]) -> None:
        self.documents.extend(documents)
        self.__init__(self.documents, self.bm25_weight, self.k)

    def search(self, query: str) -> List[Document]:
        ranked: dict[str, tuple[float, Document]] = {}
        streams = (
            (self.bm25.invoke(query), self.bm25_weight),
            (self.vector.invoke(query), self.vector_weight),
        )
        for results, weight in streams:
            for rank, doc in enumerate(results):
                score = weight * (1.0 / (rank + 60))
                previous = ranked.get(doc.page_content)
                ranked[doc.page_content] = (
                    (previous[0] + score, doc) if previous else (score, doc)
                )
        ordered = sorted(ranked.values(), key=lambda item: item[0], reverse=True)
        return [doc for _, doc in ordered[: self.k]]


documents = [
    Document(page_content="SKU-7742X specifications: gigabit router with QoS."),
    Document(page_content="Reset the router if the status light stays amber."),
    Document(page_content="WCAG 2.1 requires alt text on informative images."),
    Document(page_content="OAuth2 client credentials grant returns an access token."),
]

retriever = HybridRetriever(documents, bm25_weight=0.5, k=4)
results = retriever.search("SKU-7742X specifications")

for doc in results:
    print(doc.page_content[:100])
