from __future__ import annotations

import hashlib
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings


def _chunk_id(document: Document, index: int) -> str:
    metadata = document.metadata or {}
    source = metadata.get("source", "unknown")
    page = metadata.get("page", "")
    digest = hashlib.sha1(
        f"{source}|{page}|{index}|{document.page_content}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{digest}-{index}"


def split_documents(
    documents: Iterable[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(list(documents))

    for index, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata or {})
        word_count = len(chunk.page_content.split())
        metadata["chunk_index"] = index
        metadata["chunk_id"] = _chunk_id(chunk, index)
        metadata["char_count"] = len(chunk.page_content)
        metadata["word_count"] = word_count
        chunk.metadata = metadata

    return chunks
