from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.rag import RagEngine
from app.retriever import HybridRetriever, reciprocal_rank_fusion


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        values = [0.0] * 8
        for index, char in enumerate(text.lower()):
            values[index % 8] += (ord(char) % 13) / 13
        return values


class FakeLLM:
    def invoke(self, prompt):
        return AIMessage(content="The warranty lasts 24 months.")


def test_reciprocal_rank_fusion_prefers_shared_hits():
    shared = Document(page_content="warranty lasts 24 months", metadata={"source": "a"})
    other = Document(page_content="shipping takes five days", metadata={"source": "b"})
    fused = reciprocal_rank_fusion([[shared, other], [shared]], k=2)
    assert fused[0].page_content.startswith("warranty")


def test_rag_engine_answers_from_indexed_documents(tmp_path):
    engine = RagEngine(
        embeddings=FakeEmbeddings(),
        llm=FakeLLM(),
        persist_directory=str(tmp_path / "chroma"),
    )
    engine.ingest_documents(
        [
            Document(
                page_content="Every device includes a 24-month warranty from the purchase date.",
                metadata={"source": "handbook.md", "page": 1},
            )
        ]
    )
    result = engine.ask("How long is the warranty?")
    assert "24" in result["answer"]
    assert result["sources"]
    assert engine.chunk_count >= 1
    assert isinstance(engine.retriever, HybridRetriever)
