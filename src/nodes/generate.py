from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.utils import append_trace_step, format_documents, start_timer, stop_timer


GENERATION_PROMPT = """You are a helpful assistant. Use ONLY the following context to answer the question.
If the context does not contain the answer, say "I don't have enough information."

Context:
{retrieved_chunks}

Question: {query}

Answer:"""


def get_llm() -> Any:
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env before using the RAG pipeline."
        )

    try:
        from langchain_groq import ChatGroq
    except ImportError as exc:
        raise RuntimeError("Install langchain-groq to call Groq models.") from exc

    return ChatGroq(
        model=settings.groq_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def message_content(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(str(part) for part in content).strip()
    return str(content).strip()


def run(state: dict[str, Any]) -> dict[str, Any]:
    start = start_timer()
    documents = state.get("documents") or []
    if not documents:
        payload: dict[str, Any] = {"generation": "I don't have enough information."}
        trace = append_trace_step(
            state,
            node="generate",
            status="empty",
            duration_ms=stop_timer(start),
            detail="No retrieved documents.",
        )
        if trace is not None:
            payload["trace"] = trace
        return payload

    prompt = GENERATION_PROMPT.format(
        retrieved_chunks=format_documents(documents),
        query=state.get("query", ""),
    )
    response = get_llm().invoke(prompt)
    payload = {"generation": message_content(response)}
    trace = append_trace_step(
        state,
        node="generate",
        status="ok",
        duration_ms=stop_timer(start),
        detail=f"Generated answer from {len(documents)} documents.",
    )
    if trace is not None:
        payload["trace"] = trace
    return payload
