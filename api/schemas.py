from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)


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
