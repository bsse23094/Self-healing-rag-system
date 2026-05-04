from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document

from src.config import get_settings
from src.ingestion.embedder import embed_query, get_collection
from src.utils import append_trace_step, start_timer, stop_timer


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def _first_result(value: Any) -> list[Any]:
    if not value:
        return []
    first = value[0]
    return first if isinstance(first, list) else value


def _tokenize(text: str) -> set[str]:
    return {
        token.lower()
        for token in TOKEN_PATTERN.findall(text or "")
        if len(token) > 1
    }


def _semantic_score(distance: float | int | None) -> float:
    if distance is None:
        return 0.0
    value = max(0.0, float(distance))
    return 1.0 / (1.0 + value)


def _lexical_score(query_tokens: set[str], content: str) -> float:
    if not query_tokens:
        return 0.0
    content_tokens = _tokenize(content)
    if not content_tokens:
        return 0.0
    overlap = len(query_tokens.intersection(content_tokens))
    return overlap / len(query_tokens)


def _relevance_tier(score: float) -> str:
    if score >= 0.68:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _prepare_candidates(
    *,
    contents: list[Any],
    metadatas: list[Any],
    distances: list[Any],
    query_tokens: set[str],
    semantic_weight: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for index, content in enumerate(contents):
        if not content:
            continue
        metadata = dict(metadatas[index] or {}) if index < len(metadatas) else {}
        distance = float(distances[index]) if index < len(distances) else None
        semantic = _semantic_score(distance)
        lexical = _lexical_score(query_tokens, str(content))
        combined = (semantic_weight * semantic) + ((1.0 - semantic_weight) * lexical)
        source_key = str(metadata.get("source") or metadata.get("filename") or "unknown")
        chunk_key = str(metadata.get("chunk_id") or f"{source_key}-{index}")
        candidates.append(
            {
                "content": str(content),
                "metadata": metadata,
                "distance": distance,
                "semantic_score": semantic,
                "lexical_score": lexical,
                "combined_score": combined,
                "source_key": source_key,
                "chunk_key": chunk_key,
            }
        )

    candidates.sort(
        key=lambda item: (
            -item["combined_score"],
            -item["lexical_score"],
            -item["semantic_score"],
            item["distance"] if item["distance"] is not None else float("inf"),
        )
    )
    return candidates


def _select_diverse_candidates(
    *,
    candidates: list[dict[str, Any]],
    top_k: int,
    max_chunks_per_source: int,
) -> list[dict[str, Any]]:
    source_counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()

    for candidate in candidates:
        source_key = candidate["source_key"]
        if source_counts.get(source_key, 0) >= max_chunks_per_source:
            continue
        selected.append(candidate)
        source_counts[source_key] = source_counts.get(source_key, 0) + 1
        selected_keys.add(candidate["chunk_key"])
        if len(selected) >= top_k:
            return selected

    if len(selected) < top_k:
        for candidate in candidates:
            if candidate["chunk_key"] in selected_keys:
                continue
            selected.append(candidate)
            selected_keys.add(candidate["chunk_key"])
            if len(selected) >= top_k:
                break

    return selected


def _to_documents(candidates: list[dict[str, Any]]) -> list[Document]:
    documents: list[Document] = []
    for rank, candidate in enumerate(candidates, start=1):
        metadata = dict(candidate["metadata"])
        metadata["distance"] = candidate["distance"]
        metadata["semantic_score"] = round(candidate["semantic_score"], 4)
        metadata["lexical_score"] = round(candidate["lexical_score"], 4)
        metadata["combined_score"] = round(candidate["combined_score"], 4)
        metadata["retrieval_rank"] = rank
        metadata["relevance_tier"] = _relevance_tier(candidate["combined_score"])
        documents.append(Document(page_content=candidate["content"], metadata=metadata))
    return documents


def search_documents(
    query: str,
    *,
    top_k: int | None = None,
    settings: Any | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    query = str(query or "").strip()
    requested_k = int(top_k or settings.retrieval_k)

    if not query:
        return {
            "documents": [],
            "retrieval_stats": {"strategy": "hybrid-semantic-lexical", "reason": "empty_query"},
        }

    collection = get_collection(settings=settings)
    total_chunks = int(collection.count())
    if total_chunks == 0:
        return {
            "documents": [],
            "retrieval_stats": {
                "strategy": "hybrid-semantic-lexical",
                "reason": "empty_collection",
                "collection_total_chunks": total_chunks,
            },
        }

    query_vector = embed_query(query, settings=settings)
    if not query_vector:
        return {
            "documents": [],
            "retrieval_stats": {"strategy": "hybrid-semantic-lexical", "reason": "embedding_failed"},
        }

    candidate_k = max(requested_k, settings.retrieval_candidate_k)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    contents = _first_result(results.get("documents"))
    metadatas = _first_result(results.get("metadatas"))
    distances = _first_result(results.get("distances"))

    query_tokens = _tokenize(query)
    candidates = _prepare_candidates(
        contents=contents,
        metadatas=metadatas,
        distances=distances,
        query_tokens=query_tokens,
        semantic_weight=settings.hybrid_semantic_weight,
    )
    selected = _select_diverse_candidates(
        candidates=candidates,
        top_k=requested_k,
        max_chunks_per_source=settings.max_chunks_per_source,
    )
    documents = _to_documents(selected)

    retrieval_stats = {
        "strategy": "hybrid-semantic-lexical",
        "requested_k": requested_k,
        "candidate_k": candidate_k,
        "candidate_count": len(candidates),
        "selected_count": len(documents),
        "unique_sources": len({str(doc.metadata.get("source") or doc.metadata.get("filename") or "unknown") for doc in documents}),
        "semantic_weight": settings.hybrid_semantic_weight,
        "max_chunks_per_source": settings.max_chunks_per_source,
    }
    return {"documents": documents, "retrieval_stats": retrieval_stats}


def run(state: dict[str, Any]) -> dict[str, Any]:
    start = start_timer()
    query = str(state.get("query") or state.get("original_query") or "").strip()
    payload = search_documents(query, settings=get_settings())
    duration_ms = stop_timer(start)

    retrieval_stats = dict(payload.get("retrieval_stats") or {})
    retrieval_stats["duration_ms"] = duration_ms
    payload["retrieval_stats"] = retrieval_stats

    detail = (
        f"{retrieval_stats.get('selected_count', 0)} selected from "
        f"{retrieval_stats.get('candidate_count', 0)} candidates"
    )
    trace = append_trace_step(
        state,
        node="retrieve",
        status="ok" if payload.get("documents") else "empty",
        duration_ms=duration_ms,
        detail=detail,
    )
    if trace is not None:
        payload["trace"] = trace
    return payload
