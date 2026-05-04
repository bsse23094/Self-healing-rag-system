from __future__ import annotations

from typing import Any

from src.nodes.generate import get_llm, message_content
from src.utils import append_trace_step, format_documents, parse_json_object, start_timer, stop_timer


GRADING_PROMPT = """You are a grader checking if an LLM answer is grounded in the provided documents.

Documents:
{documents}

Generated Answer:
{generation}

Does the answer use ONLY information from the documents?
Respond with JSON: {{ "score": "yes" | "no", "reason": "..." }}"""


def run(state: dict[str, Any]) -> dict[str, Any]:
    start = start_timer()
    documents = state.get("documents") or []
    generation = str(state.get("generation") or "").strip()

    if not documents:
        payload: dict[str, Any] = {"grade": "fail", "grade_reason": "No documents were retrieved."}
        trace = append_trace_step(
            state,
            node="grade",
            status="fail",
            duration_ms=stop_timer(start),
            detail="No documents to validate against.",
        )
        if trace is not None:
            payload["trace"] = trace
        return payload

    if not generation:
        payload = {"grade": "fail", "grade_reason": "No answer was generated."}
        trace = append_trace_step(
            state,
            node="grade",
            status="fail",
            duration_ms=stop_timer(start),
            detail="Empty generated answer.",
        )
        if trace is not None:
            payload["trace"] = trace
        return payload

    if "i don't have enough information" in generation.lower():
        payload = {
            "grade": "fail",
            "grade_reason": "The answer says the retrieved context was insufficient.",
        }
        trace = append_trace_step(
            state,
            node="grade",
            status="fail",
            duration_ms=stop_timer(start),
            detail="Generated answer explicitly reported insufficient context.",
        )
        if trace is not None:
            payload["trace"] = trace
        return payload

    prompt = GRADING_PROMPT.format(
        documents=format_documents(documents),
        generation=generation,
    )
    response = get_llm().invoke(prompt)
    payload = parse_json_object(message_content(response))

    score = str(payload.get("score", "no")).strip().lower()
    reason = str(payload.get("reason") or "No grading reason returned.")
    grade = "pass" if score == "yes" else "fail"
    result = {"grade": grade, "grade_reason": reason}
    trace = append_trace_step(
        state,
        node="grade",
        status=grade,
        duration_ms=stop_timer(start),
        detail=reason,
    )
    if trace is not None:
        result["trace"] = trace
    return result
