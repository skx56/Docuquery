"""Load individual files or stream a directory of documents."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_text_file(file_path):
    loader = TextLoader(str(file_path), encoding="utf-8")
    return loader.load()


def pdf_loader(pdf_path):
    loader = PyPDFLoader(str(pdf_path), mode="page")
    return loader.lazy_load()


def lazy_loader(directory: Path):
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            documents = pdf_loader(path)
        elif suffix in {".txt", ".md"}:
            documents = load_text_file(path)
        else:
            continue

        for doc in documents:
            doc.page_content = doc.page_content.strip()
            if doc.page_content:
                # Keep a stable, one-based reference for both vector stores.
                doc.metadata = {
                    "source": path.relative_to(directory).as_posix(),
                    "page": doc.metadata.get("page", 0) + 1,
                }
                yield doc
