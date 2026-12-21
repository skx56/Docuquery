from langchain_core.documents import Document

from app import rerank


def test_reranking_preserves_sources_and_limits_results(monkeypatch):
    docs = [Document(page_content=str(i), metadata={"page": i}) for i in range(7)]
    monkeypatch.setattr(rerank, "score_pairs", lambda q, texts: [0, 1, 9, 3, 2, -1, 4])
    assert rerank.rerank("query", docs) == [docs[i] for i in (2, 6, 3, 4, 1)]
