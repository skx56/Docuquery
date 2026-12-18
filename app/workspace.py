"""One request owns one temporary document index."""

from contextlib import ExitStack
from typing import Annotated

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import chat_model, encoder
from .rag_pipeline import FALLBACK, answer_chain, create_kb, format_docs


class Page(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    source: str = Field(min_length=1, max_length=180, pattern=r"^[^\r\n]+$")
    page: int = Field(ge=1, le=500)
    text: str = Field(min_length=1, max_length=100000)


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1500)
    pages: Annotated[list[Page], Field(min_length=1, max_length=200)]

    @model_validator(mode="after")
    def limit_corpus(self):
        if sum(len(p.text) for p in self.pages) > 100000:
            raise ValueError("Select fewer pages")
        return self


def ask_documents(body):
    pages = [
        Document(page_content=p.text, metadata={"source": p.source, "page": p.page})
        for p in body.pages
    ]
    model = chat_model()
    with ExitStack() as cleanup:
        retriever = create_kb(pages, encoder(), model, cleanup=cleanup)
        matches = retriever.invoke(body.question)
        context = format_docs(matches)
        answer = (
            answer_chain(model).invoke({"question": body.question, "context": context})
            if context
            else FALLBACK
        )
        return {
            "answer": answer,
            "sources": [
                {
                    "source": doc.metadata["source"],
                    "page": doc.metadata["page"],
                    "text": doc.page_content,
                }
                for doc in matches
            ],
        }
