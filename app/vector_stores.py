from hashlib import sha256
from uuid import uuid4

from langchain_chroma import Chroma


def create_vectorstore(chunks, embeddings, database_url=None, *, namespace="default"):
    keys = [doc.metadata["key"] for doc in chunks]
    if not database_url:
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            ids=keys,
            collection_name="docs_" + uuid4().hex,
        )

    from langchain_postgres import PGVector

    corpus = sha256(
        (
            namespace + ":" + "".join(keys) + "".join(d.page_content for d in chunks)
        ).encode()
    ).hexdigest()
    vectorstore = PGVector(
        embeddings=embeddings,
        connection=database_url,
        collection_name="docuquery_" + corpus,
        use_jsonb=True,
    )
    ids = [corpus + key for key in keys]
    existing = {d.id for d in vectorstore.get_by_ids(ids)}
    missing = [(i, d) for i, d in zip(ids, chunks) if i not in existing]
    if missing:
        vectorstore.add_documents([d for _, d in missing], ids=[i for i, _ in missing])
    return vectorstore


def similarity_search_with_scores(vectorstore, query, k=3, source=None):
    criteria = {"source": source} if source else None
    return vectorstore.similarity_search_with_score(query, k=k, filter=criteria)
