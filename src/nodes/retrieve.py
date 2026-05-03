from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from src.config import get_settings
from src.ingestion.embedder import embed_query, get_collection


def _first_result(value: Any) -> list[Any]:
    if not value:
        return []
    first = value[0]
    return first if isinstance(first, list) else value


def run(state: dict[str, Any]) -> dict[str, list[Document]]:
    settings = get_settings()
    query = str(state.get("query") or state.get("original_query") or "").strip()
    if not query:
        return {"documents": []}

    collection = get_collection(settings=settings)
    if collection.count() == 0:
        return {"documents": []}

    query_vector = embed_query(query, settings=settings)
    if not query_vector:
        return {"documents": []}

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=settings.retrieval_k,
        include=["documents", "metadatas", "distances"],
    )

    contents = _first_result(results.get("documents"))
    metadatas = _first_result(results.get("metadatas"))
    distances = _first_result(results.get("distances"))

    documents: list[Document] = []
    for index, content in enumerate(contents):
        if not content:
            continue
        metadata = dict(metadatas[index] or {}) if index < len(metadatas) else {}
        if index < len(distances):
            metadata["distance"] = float(distances[index])
        documents.append(Document(page_content=content, metadata=metadata))

    return {"documents": documents}
