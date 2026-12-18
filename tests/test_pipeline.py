from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from app.agent import build_graph, pack
from app.indexing import load_pages, split_pages
from app.retrieval import Index, fuse
from app.strategies import compress, follow_links, late_pool, page_score


class LocalEmbeddings(Embeddings):
    def embed_query(self, text):
        return [
            float(word in text.lower()) for word in ("router", "return", "warranty")
        ] + [0.1]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture(scope="module")
def index():
    chunks = list(split_pages(load_pages(Path("documents"))))
    return Index(chunks, LocalEmbeddings())


def test_search(index):
    docs = index.search("warranty", k=1)
    assert "two years" in docs[0].page_content
    assert index.search("router", source="missing.md") == []
    assert "[handbook.md p.1]" in pack(docs)
    assert pack(docs, 1) == ""


def test_fusion(index):
    a, b = index.chunks[:2]
    assert fuse([[a, b], [b]], 1) == [b]


def test_rewrite(index):
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(content=t) for t in ["NO", "warranty", "YES", "two years"]
    ]
    result = build_graph(index, model, agentic=True).invoke(
        {"question": "How long am I covered?"}
    )
    assert result["tries"] == 2
    assert result["answer"] == "two years"
    assert "two years" in model.invoke.call_args.args[0][1][1]


def test_bounded_retry(index):
    model = Mock()
    model.invoke.return_value = AIMessage(content="NO")
    result = build_graph(index, model, agentic=True).invoke({"question": "Who won?"})
    assert model.invoke.call_count == 3
    assert "enough evidence" in result["answer"]


def test_grounding(index):
    llm = Mock()
    llm.invoke.return_value = AIMessage(content="30 days")
    result = build_graph(index, llm).invoke({"question": "return"})
    assert result["answer"] == "30 days"
    assert "30 calendar days" in result["context"]


def test_strategies():
    assert follow_links(
        [("A", "owns", "B"), ("B", "uses", "C")], "A", ["owns", "uses"]
    ) == ["C"]
    assert late_pool([[1, 2], [3, 4]], [(0, 2)]).tolist() == [[2, 3]]
    assert page_score([[1, 0], [0, 1]], [[1, 0], [0, 1]]) == 2
    model = Mock()
    model.invoke.return_value = AIMessage(content="approved\ninvented")
    assert compress("approved\nother", "?", model) == "approved"


def test_source_filter_and_contextual_text(tmp_path):
    (tmp_path / "one.md").write_text("It lasts two years.")
    (tmp_path / "two.txt").write_text("A router has ports.")
    chunks = list(split_pages(load_pages(tmp_path)))
    chunks[0].metadata["index_text"] = "Generated warranty description"
    idx = Index(chunks, LocalEmbeddings())
    docs = idx.search("router", source="one.md")
    assert len(docs) == 1
    assert docs[0].page_content == "It lasts two years."


def test_cli(monkeypatch, capsys):
    from app import __main__ as cli

    model = Mock()
    model.invoke.return_value = AIMessage(content="30 days [handbook.md p.1]")
    monkeypatch.setattr(cli, "encoder", LocalEmbeddings)
    monkeypatch.setattr(cli, "chat_model", lambda: model)
    monkeypatch.setattr("sys.argv", ["app", "return", "--parent", "--show-context"])
    cli.main()
    output = capsys.readouterr().out
    assert "30 calendar days" in output
    assert "30 days [handbook.md p.1]" in output


def test_semantic_split():
    from app.indexing import topic_blocks

    blocks = topic_blocks("Router. Router. Warranty. Warranty.", LocalEmbeddings())
    assert blocks == ["Router. Router.", "Warranty. Warranty."]
