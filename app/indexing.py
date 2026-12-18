"""Extract pages, preserve provenance, then split at paragraph or topic boundaries."""

import hashlib
import itertools
import re
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_pages(folder: Path):
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() == ".pdf":
            pages = (p.extract_text() or "" for p in PdfReader(path).pages)
        elif path.suffix.lower() in {".md", ".txt"}:
            pages = [path.read_text(encoding="utf-8")]
        else:
            continue
        for number, text in enumerate(pages, 1):
            if text.strip():
                yield Document(
                    page_content=text.strip(),
                    metadata={
                        "source": path.relative_to(folder).as_posix(),
                        "page": number,
                    },
                )


def topic_blocks(text, embeddings):
    sentences = re.split(r"(?<=[.?!])\s+", text)
    if len(sentences) < 3:
        return [text]
    vectors = np.asarray(embeddings.embed_documents(sentences), dtype=float)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    cutoff = np.percentile(distances, 90)
    starts = [0, *(np.flatnonzero(distances > cutoff) + 1), len(sentences)]
    return [" ".join(sentences[a:b]) for a, b in itertools.pairwise(starts)]


def split_pages(pages, semantic_encoder=None):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    for page in pages:
        blocks = [page.page_content]
        if semantic_encoder is not None:
            blocks = topic_blocks(page.page_content, semantic_encoder)
        for n, chunk in enumerate(splitter.create_documents(blocks)):
            chunk.metadata.update(page.metadata, chunk=n)
            digest = hashlib.sha256(
                f"{chunk.metadata}:{chunk.page_content}".encode()
            ).hexdigest()
            chunk.metadata["key"] = digest
            yield chunk
