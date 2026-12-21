"""End-to-end RAG engine: ingest, hybrid retrieve, answer with sources."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings, get_settings
from app.ingest import chunk_documents, load_directory, load_file
from app.llm import create_chat_model
from app.retriever import HybridRetriever

FALLBACK = "I don't have enough information in the indexed documents to answer that."


class RagEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        embeddings=None,
        llm=None,
        persist_directory: str | None = None,
    ):
        self.settings = settings or get_settings()
        self.embeddings = embeddings or self._default_embeddings()
        self.llm = llm or create_chat_model(self.settings.primary_model, self.settings)
        self.persist_directory = persist_directory or self.settings.chroma_dir
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self.vectorstore = Chroma(
            collection_name=self.settings.chroma_collection,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        self._chunks = self._load_chunks()
        self.retriever = HybridRetriever(
            self.vectorstore, self._chunks, k=self.settings.retrieval_k
        )

    def _default_embeddings(self):
        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=self.settings.openai_api_key,
            )
        return OllamaEmbeddings(
            model=self.settings.embedding_model,
            base_url=self.settings.ollama_base_url,
        )

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def list_sources(self) -> list[dict]:
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            source = str(chunk.metadata.get("source", "unknown"))
            counts[source] = counts.get(source, 0) + 1
        return [{"source": source, "chunks": count} for source, count in sorted(counts.items())]

    def ensure_seeded(self, documents_dir: str | Path | None = None) -> dict:
        if self.chunk_count:
            return {"files": len(self.list_sources()), "chunks": self.chunk_count, "seeded": False}
        return self.ingest_directory(documents_dir or self.settings.documents_dir)

    def ingest_directory(self, directory: str | Path) -> dict:
        path = Path(directory)
        documents = load_directory(path)
        chunks = self.ingest_documents(documents)
        files = len({doc.metadata.get("source") for doc in documents})
        return {"files": files, "chunks": chunks, "seeded": True}

    def ingest_file(self, path: str | Path) -> dict:
        documents = load_file(Path(path))
        chunks = self.ingest_documents(documents)
        return {"files": 1 if documents else 0, "chunks": chunks, "seeded": True}

    def ingest_documents(self, documents: list[Document]) -> int:
        chunks = chunk_documents(documents)
        if not chunks:
            return 0
        ids = [self._chunk_id(chunk) for chunk in chunks]
        self.vectorstore.add_documents(chunks, ids=ids)
        self._chunks = self._load_chunks()
        self.retriever = HybridRetriever(
            self.vectorstore, self._chunks, k=self.settings.retrieval_k
        )
        return len(chunks)

    def retrieve(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)

    def ask(self, question: str, agentic: bool = False, on_progress=None) -> dict:
        def emit(stage: str, message: str, progress: int) -> None:
            if on_progress:
                on_progress(stage, message, progress)

        sources = ", ".join(item["source"] for item in self.list_sources()) or "no uploaded documents"
        emit("search", f"Searching {sources}", 30)
        matches = self.retrieve(question)
        rewritten = None
        if agentic and self._needs_retry(question, matches):
            emit("rewrite", "Rewriting the query and searching again", 50)
            rewritten = self._rewrite(question)
            matches = self.retrieve(rewritten) or matches
        emit("rank", f"Found {len(matches)} matching passage{'s' if len(matches) != 1 else ''}", 65)

        if not matches:
            return {
                "answer": FALLBACK,
                "sources": [],
                "model_used": "retriever",
                "rewritten_query": rewritten,
            }

        context = "\n\n".join(
            f"[{doc.metadata.get('source', 'unknown')} p.{doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in matches
        )
        prompt = (
            "Answer the question using only the context below. "
            "If the context is insufficient, say you do not have enough information. "
            "Cite the source names you used.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        emit("generate", f"Writing the answer with {self.settings.primary_model}", 82)
        response = self.llm.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        if isinstance(content, list):
            content = "".join(str(part) for part in content)
        answer = str(content).strip() or FALLBACK
        return {
            "answer": answer,
            "sources": [
                {
                    "source": str(doc.metadata.get("source", "unknown")),
                    "page": doc.metadata.get("page"),
                    "content": doc.page_content,
                }
                for doc in matches
            ],
            "model_used": self.settings.primary_model,
            "rewritten_query": rewritten,
        }

    def _needs_retry(self, question: str, matches: list[Document]) -> bool:
        if not matches:
            return True
        tokens = {token for token in question.lower().split() if len(token) > 3}
        if not tokens:
            return False
        joined = " ".join(doc.page_content.lower() for doc in matches)
        return not any(token in joined for token in tokens)

    def _rewrite(self, question: str) -> str:
        prompt = (
            "Rewrite the question as a short search query for a document store. "
            f"Return only the rewritten query.\nQuestion: {question}"
        )
        try:
            response = self.llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            rewritten = str(content).strip()
            return rewritten or question
        except Exception:
            return question

    def _load_chunks(self) -> list[Document]:
        stored = self.vectorstore.get(include=["documents", "metadatas"])
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        chunks = []
        for text, metadata in zip(documents, metadatas):
            if text:
                chunks.append(Document(page_content=text, metadata=metadata or {}))
        return chunks

    @staticmethod
    def _chunk_id(chunk: Document) -> str:
        raw = (
            f"{chunk.metadata.get('source')}|{chunk.metadata.get('page')}|"
            f"{chunk.page_content}"
        )
        return hashlib.sha256(raw.encode()).hexdigest()
