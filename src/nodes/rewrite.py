from __future__ import annotations

from typing import Any

from src.nodes.generate import get_llm, message_content


REWRITE_PROMPT = """The following question failed to get a grounded answer from the document store.
Rewrite it to be more specific, use different keywords, or decompose it.

Original question: {query}

Rewritten question (return ONLY the question, nothing else):"""


def run(state: dict[str, Any]) -> dict[str, int | str]:
    query = str(state.get("query") or state.get("original_query") or "").strip()
    retry_count = int(state.get("retry_count", 0)) + 1

    response = get_llm().invoke(REWRITE_PROMPT.format(query=query))
    rewritten_query = message_content(response).strip().strip('"')

    return {
        "query": rewritten_query or query,
        "retry_count": retry_count,
    }
