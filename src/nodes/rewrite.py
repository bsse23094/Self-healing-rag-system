from __future__ import annotations

from typing import Any

from src.nodes.generate import get_llm, message_content
from src.utils import append_trace_step, start_timer, stop_timer


REWRITE_PROMPT = """The following question failed to get a grounded answer from the document store.
Rewrite it to be more specific, use different keywords, or decompose it.

Original question: {query}

Rewritten question (return ONLY the question, nothing else):"""


def run(state: dict[str, Any]) -> dict[str, Any]:
    start = start_timer()
    query = str(state.get("query") or state.get("original_query") or "").strip()
    retry_count = int(state.get("retry_count", 0)) + 1

    response = get_llm().invoke(REWRITE_PROMPT.format(query=query))
    rewritten_query = message_content(response).strip().strip('"')
    final_query = rewritten_query or query

    rewrite_history = list(state.get("rewrite_history") or [])
    rewrite_history.append(final_query)

    payload: dict[str, Any] = {
        "query": final_query,
        "retry_count": retry_count,
        "rewrite_history": rewrite_history,
    }
    trace = append_trace_step(
        state,
        node="rewrite",
        status="ok",
        duration_ms=stop_timer(start),
        detail=f"Retry {retry_count}: rewritten query produced.",
    )
    if trace is not None:
        payload["trace"] = trace
    return payload
