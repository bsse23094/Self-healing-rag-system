from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, HTTPException

from api.schemas import QueryRequest, QueryResponse
from src.graph.builder import build_graph, initial_state
from src.utils import document_to_source


router = APIRouter()


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = get_graph().invoke(initial_state(question))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sources = [document_to_source(document) for document in result.get("documents", [])]
    give_up = bool(result.get("give_up"))
    return QueryResponse(
        answer=result.get("generation") or "I don't know",
        status="give_up" if give_up else "success",
        question=question,
        final_query=result.get("query") or question,
        retries=int(result.get("retry_count", 0)),
        grade_reason=result.get("grade_reason"),
        sources=sources,
    )
