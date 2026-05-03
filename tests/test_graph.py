from __future__ import annotations

from langchain_core.documents import Document

from src.graph import builder
from src.nodes import generate, grade, retrieve, rewrite


def test_graph_returns_answer_on_pass(monkeypatch):
    monkeypatch.setattr(
        retrieve,
        "run",
        lambda state: {"documents": [Document(page_content="Refunds are available.")]},
    )
    monkeypatch.setattr(generate, "run", lambda state: {"generation": "Refunds are available."})
    monkeypatch.setattr(grade, "run", lambda state: {"grade": "pass", "grade_reason": "ok"})

    result = builder.build_graph().invoke(builder.initial_state("Refunds?"))

    assert result["generation"] == "Refunds are available."
    assert result["grade"] == "pass"
    assert result["give_up"] is False


def test_graph_gives_up_after_retry_limit(monkeypatch):
    monkeypatch.setattr(
        retrieve,
        "run",
        lambda state: {"documents": [Document(page_content="No matching policy.")]},
    )
    monkeypatch.setattr(generate, "run", lambda state: {"generation": "Unsupported answer."})
    monkeypatch.setattr(grade, "run", lambda state: {"grade": "fail", "grade_reason": "no"})
    monkeypatch.setattr(
        rewrite,
        "run",
        lambda state: {
            "query": "rewritten question",
            "retry_count": int(state.get("retry_count", 0)) + 1,
        },
    )

    result = builder.build_graph().invoke(builder.initial_state("Bad question?"))

    assert result["give_up"] is True
    assert result["generation"] == "I don't know"
    assert result["retry_count"] == 2
