from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, HTTPException

from api.schemas import (
    IngestRequest,
    IngestResponse,
    QueryAdvancedResponse,
    QueryRequest,
    QueryResponse,
    QueryTrace,
    VectorSearchRequest,
    VectorSearchResponse,
    VectorStoreStatus,
)
from src.config import get_settings
from src.graph.builder import build_graph, initial_state
from src.ingestion.embedder import ingest_path, vectorstore_status
from src.nodes.retrieve import search_documents
from src.utils import document_to_source


router = APIRouter()


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


def _normalize_trace(result: dict) -> QueryTrace:
    trace = dict(result.get("trace") or {})
    steps = list(trace.get("steps") or [])
    if not any(str(step.get("node")) == "complete" for step in steps):
        steps.append(
            {
                "node": "complete",
                "status": "give_up" if bool(result.get("give_up")) else "success",
                "duration_ms": 0.0,
                "detail": "Final response prepared.",
            }
        )
    trace["steps"] = steps
    trace["rewrites"] = list(result.get("rewrite_history") or [])
    trace["retrieval_stats"] = dict(result.get("retrieval_stats") or {})
    termination = str(trace.get("termination") or "").strip()
    if not termination or termination == "in_progress":
        trace["termination"] = (
            "max_retries_exceeded"
            if bool(result.get("give_up"))
            else "success"
        )
    return QueryTrace(**trace)


def _query_response_from_result(question: str, result: dict) -> QueryResponse:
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


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = get_graph().invoke(initial_state(question))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _query_response_from_result(question, result)


@router.post("/query/advanced", response_model=QueryAdvancedResponse)
def query_advanced(request: QueryRequest) -> QueryAdvancedResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = get_graph().invoke(initial_state(question))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    base = _query_response_from_result(question, result)
    return QueryAdvancedResponse(**base.model_dump(), trace=_normalize_trace(result))


@router.get("/vectorstore/status", response_model=VectorStoreStatus)
def get_vectorstore_status() -> VectorStoreStatus:
    return VectorStoreStatus(**vectorstore_status())


@router.post("/vectorstore/search", response_model=VectorSearchResponse)
def vectorstore_search(request: VectorSearchRequest) -> VectorSearchResponse:
    try:
        payload = search_documents(request.query, top_k=request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    documents = payload.get("documents") or []
    retrieval_stats = dict(payload.get("retrieval_stats") or {})
    strategy = str(retrieval_stats.get("strategy") or "hybrid-semantic-lexical")
    return VectorSearchResponse(
        query=request.query,
        top_k=request.top_k,
        strategy=strategy,
        retrieval_stats=retrieval_stats,
        results=[document_to_source(document, max_chars=900) for document in documents],
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    settings = get_settings()
    input_path = request.input_path or str(settings.documents_dir)

    try:
        result = ingest_path(input_path, reset=request.reset)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(**result)
