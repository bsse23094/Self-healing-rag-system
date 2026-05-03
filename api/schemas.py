from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)


class IngestRequest(BaseModel):
    input_path: str | None = None
    reset: bool = False


class IngestResponse(BaseModel):
    raw_documents: int = 0
    chunks: int = 0
    inserted: int = 0
    collection: str
    total_chunks: int
    ingested: bool = True
    message: str = "Documents were chunked, embedded, and stored."


class VectorStoreStatus(BaseModel):
    collection: str
    total_chunks: int
    persist_dir: str
    documents_dir: str


class SourceDocument(BaseModel):
    content: str
    metadata: dict[str, Any]
    score: float | int | None = None


class QueryResponse(BaseModel):
    answer: str
    status: Literal["success", "give_up"]
    question: str
    final_query: str
    retries: int
    grade_reason: str | None = None
    sources: list[SourceDocument]
