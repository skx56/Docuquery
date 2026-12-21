from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from app.agentic_rag import build_agentic_rag_graph
from app.document_loaders import lazy_loader
from app.graphrag_intro import build_knowledge_graph, traverse_graph_for_answer
from app.late_chunking import late_pool
from app.multimodal_rag import page_score
from app.prod_hybrid_search import hybrid_retrieve
from app.rag_pipeline import FALLBACK, build_rag_chain, create_kb, format_docs
from app.text_splitters import document_splitter


class LocalEmbeddings(Embeddings):
    def embed_query(self, text):
        return [
            float(word in text.lower()) for word in ("router", "return", "warranty")
        ] + [0.1]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def pages():
    return list(lazy_loader(Path("documents")))


def test_load_split(tmp_path):
    (tmp_path / "one.txt").write_text("alpha " * 200)
    (tmp_path / "two.md").write_text("beta")
    (tmp_path / "skip.csv").write_text("gamma")
    chunks = document_splitter(lazy_loader(tmp_path))
    assert len(chunks) > 2
    assert all(len(d.page_content) <= 500 and d.metadata["page"] == 1 for d in chunks)
    assert {d.metadata["source"] for d in chunks} == {"one.txt", "two.md"}


def test_search(pages):
    retriever = create_kb(pages, LocalEmbeddings(), None)
    docs = retriever.invoke("warranty")
    assert "two years" in docs[0].page_content
    assert "[handbook.md p.1]" in format_docs(docs)
    assert format_docs(docs, 1) == ""
    with pytest.raises(ValueError, match="source"):
        create_kb(pages, LocalEmbeddings(), None, source="missing.md")


def test_fusion(pages):
    a, b = document_splitter(pages)[:2]
    first, second = Mock(), Mock()
    first.invoke.return_value = [a, b]
    second.invoke.return_value = [b]
    assert hybrid_retrieve("test", [first, second], [0.5, 0.5], 1) == [b]


def test_rewrite(pages):
    queries = []

    def search(q):
        queries.append(q)
        return pages

    model = FakeListChatModel(responses=["0", "warranty", "1", "two years"])
    result = build_agentic_rag_graph(RunnableLambda(search), model).invoke(
        {"query": "covered?", "max_retries": 1}
    )
    assert queries == ["covered?", "warranty"]
    assert result["generation"] == "two years"
    assert "two years" in result["context"]


def test_bounded_retry(pages):
    model = FakeListChatModel(responses=["0", "reword", "invalid"])
    result = build_agentic_rag_graph(RunnableLambda(lambda _: pages), model).invoke(
        {"query": "Who won?", "max_retries": 1}
    )
    assert result["retry_count"] == 1
    assert result["generation"] == FALLBACK


def test_grounding(pages):
    llm = FakeListChatModel(responses=["30 days"])
    result = build_rag_chain(create_kb(pages, LocalEmbeddings(), llm), llm).invoke(
        "return"
    )
    assert result["answer"] == "30 days"
    assert "30 calendar days" in result["context"]


def test_strategies():
    graph = build_knowledge_graph([("A", "owns", "B"), ("B", "uses", "C")])
    assert traverse_graph_for_answer(graph, "A", ["owns", "uses"]) == ["C"]
    assert late_pool([[1, 2], [3, 4]], [(0, 2)]).tolist() == [[2, 3]]
    assert page_score([[1, 0], [0, 1]], [[1, 0], [0, 1]]) == 2


@pytest.mark.parametrize("parent", [True, False])
def test_source_filter_and_contextual_text(tmp_path, parent):
    (tmp_path / "one.md").write_text("It lasts two years.")
    (tmp_path / "two.txt").write_text("A router has ports.")
    model = FakeListChatModel(responses=["Generated warranty description"])
    retriever = create_kb(
        list(lazy_loader(tmp_path)),
        LocalEmbeddings(),
        model,
        contextual=True,
        source="one.md",
        parent=parent,
    )
    docs = retriever.invoke("router")
    assert len(docs) == 1
    assert docs[0].page_content == "It lasts two years."


def test_cli(monkeypatch, capsys):
    from app import __main__ as cli

    model = FakeListChatModel(responses=["30 days [handbook.md p.1]"])
    monkeypatch.setattr(cli, "encoder", LocalEmbeddings)
    monkeypatch.setattr(cli, "chat_model", lambda: model)
    monkeypatch.setattr("sys.argv", ["app", "return", "--parent", "--show-context"])
    cli.main()
    output = capsys.readouterr().out
    assert "30 calendar days" in output
    assert "30 days [handbook.md p.1]" in output


def test_advanced_retrieval():
    pages = [
        Document(
            page_content="Router. Router. Warranty. Warranty.",
            metadata={"source": "a", "page": 1},
        )
    ]
    model = FakeListChatModel(
        responses=["warranty\ncoverage", "Warranty.\ninvented", "Warranty."]
    )
    retriever = create_kb(
        pages, LocalEmbeddings(), model, semantic=True, multi=True, compress=True
    )
    docs = retriever.invoke("coverage")
    assert docs and all(d.page_content == "Warranty." for d in docs)


def test_pdf_page_numbers(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    pdf = PdfWriter()
    pdf.add_blank_page(width=200, height=200)
    page = pdf.add_blank_page(width=200, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 20 50 Td (Sample text) Tj ET")
    page[NameObject("/Contents")] = pdf._add_object(content)
    pdf.write(tmp_path / "notice.pdf")
    docs = list(lazy_loader(tmp_path))
    assert len(docs) == 1
    assert docs[0].page_content == "Sample text"
    assert docs[0].metadata == {"source": "notice.pdf", "page": 2}


def test_comparison(pages):
    from app.long_context_vs_rag import compare_latency

    model = FakeListChatModel(responses=["30 days"])
    retriever = create_kb(pages, LocalEmbeddings(), model)
    results = list(compare_latency("return window?", pages, retriever, model))
    assert [r["method"] for r in results] == ["long_context", "rag"]
    assert all(r["answer"] == "30 days" for r in results)


def test_low_average_retries_even_with_one_match(pages):
    seen = []

    def retrieve(query):
        seen.append(query)
        return [pages[0]] * 3

    llm = FakeListChatModel(
        responses=[
            "1",
            "0",
            "0",
            "first rewrite",
            "0",
            "0",
            "0",
            "second rewrite",
            "0.8",
            "0.9",
            "invalid",
            "answered",
        ]
    )
    result = build_agentic_rag_graph(RunnableLambda(retrieve), llm).invoke(
        {"query": "original"}
    )
    assert seen == ["original", "first rewrite", "second rewrite"]
    assert result["relevance_score"] == pytest.approx(1.7 / 3)
    assert len(result["documents"]) == 2
    assert result["generation"] == "answered"
