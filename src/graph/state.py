from __future__ import annotations

from typing import Any, Literal, TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict, total=False):
    query: str
    original_query: str
    documents: list[Document]
    generation: str
    grade: Literal["pass", "fail"]
    grade_reason: str
    retry_count: int
    rewrite_history: list[str]
    retrieval_stats: dict[str, Any]
    termination_reason: str
    trace: dict[str, Any]
    give_up: bool
