from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.config import Settings, get_settings
from src.ingestion.chunker import split_documents
from src.ingestion.loader import load_documents
from src.utils import clean_metadata


def get_embedding_function(settings: Settings | None = None) -> Any:
    settings = settings or get_settings()
    try:
        from chromadb.utils import embedding_functions
    except ImportError as exc:
        raise RuntimeError("Install chromadb to create embeddings.") from exc

    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model,
            local_files_only=True,
        )
    except Exception:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )


def get_chroma_client(settings: Settings | None = None) -> Any:
    settings = settings or get_settings()
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("Install chromadb to use the vector store.") from exc

    return chromadb.PersistentClient(path=str(settings.chroma_persist_dir))


def get_collection(client: Any | None = None, settings: Settings | None = None) -> Any:
    settings = settings or get_settings()
    client = client or get_chroma_client(settings)
    return client.get_or_create_collection(
        name=settings.chroma_collection_name,
        embedding_function=get_embedding_function(settings),
        metadata={"hnsw:space": "cosine"},
    )


def upsert_documents(collection: Any, documents: list[Document]) -> int:
    if not documents:
        return 0

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, str | int | float | bool]] = []

    for index, document in enumerate(documents):
        metadata = clean_metadata(document.metadata)
        chunk_id = str(metadata.get("chunk_id") or f"chunk-{index}")
        ids.append(chunk_id)
        texts.append(document.page_content)
        metadatas.append(metadata)

    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    return len(ids)


def ingest_path(input_path: str | Path, reset: bool = False) -> dict[str, int | str]:
    settings = get_settings()
    client = get_chroma_client(settings)

    if reset:
        try:
            client.delete_collection(settings.chroma_collection_name)
        except Exception:
            pass

    collection = get_collection(client=client, settings=settings)
    raw_documents = load_documents(input_path)
    chunks = split_documents(raw_documents)
    inserted = upsert_documents(collection, chunks)

    return {
        "raw_documents": len(raw_documents),
        "chunks": len(chunks),
        "inserted": inserted,
        "collection": settings.chroma_collection_name,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB.")
    parser.add_argument(
        "--input",
        default=str(settings.documents_dir),
        help="File or directory containing .txt, .md, or .pdf documents.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing Chroma collection before ingesting.",
    )
    args = parser.parse_args()

    result = ingest_path(args.input, reset=args.reset)
    print(
        "Ingested {inserted} chunks from {raw_documents} raw document(s) "
        "into collection '{collection}'.".format(**result)
    )


if __name__ == "__main__":
    main()
