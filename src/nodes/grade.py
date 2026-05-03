from __future__ import annotations

from typing import Any

from src.nodes.generate import get_llm, message_content
from src.utils import format_documents, parse_json_object


GRADING_PROMPT = """You are a grader checking if an LLM answer is grounded in the provided documents.

Documents:
{documents}

Generated Answer:
{generation}

Does the answer use ONLY information from the documents?
Respond with JSON: {{ "score": "yes" | "no", "reason": "..." }}"""


def run(state: dict[str, Any]) -> dict[str, str]:
    documents = state.get("documents") or []
    generation = str(state.get("generation") or "").strip()

    if not documents:
        return {"grade": "fail", "grade_reason": "No documents were retrieved."}

    if not generation:
        return {"grade": "fail", "grade_reason": "No answer was generated."}

    if "i don't have enough information" in generation.lower():
        return {
            "grade": "fail",
            "grade_reason": "The answer says the retrieved context was insufficient.",
        }

    prompt = GRADING_PROMPT.format(
        documents=format_documents(documents),
        generation=generation,
    )
    response = get_llm().invoke(prompt)
    payload = parse_json_object(message_content(response))

    score = str(payload.get("score", "no")).strip().lower()
    reason = str(payload.get("reason") or "No grading reason returned.")
    grade = "pass" if score == "yes" else "fail"
    return {"grade": grade, "grade_reason": reason}
