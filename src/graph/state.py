from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict, total=False):
    query: str
    original_query: str
    documents: list[Document]
    generation: str
    grade: Literal["pass", "fail"]
    grade_reason: str
    retry_count: int
    give_up: bool
