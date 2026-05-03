from __future__ import annotations

import argparse
from typing import Any

from langgraph.graph import END, StateGraph

from src.graph.router import grade_router, retry_router
from src.graph.state import RAGState
from src.nodes import generate, grade, retrieve, rewrite


def give_up_node(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "give_up": True,
        "generation": "I don't know",
        "grade_reason": state.get("grade_reason") or "Max retries exceeded.",
    }


def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve.run)
    graph.add_node("generate", generate.run)
    graph.add_node("grade", grade.run)
    graph.add_node("rewrite", rewrite.run)
    graph.add_node("give_up", give_up_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "grade")
    graph.add_conditional_edges(
        "grade",
        grade_router,
        {
            "pass": END,
            "fail": "rewrite",
        },
    )
    graph.add_conditional_edges(
        "rewrite",
        retry_router,
        {
            "retrieve": "retrieve",
            "give_up": "give_up",
        },
    )
    graph.add_edge("give_up", END)

    return graph.compile()


def initial_state(question: str) -> RAGState:
    return {
        "query": question,
        "original_query": question,
        "retry_count": 0,
        "give_up": False,
    }


def run_pipeline(question: str) -> RAGState:
    return build_graph().invoke(initial_state(question))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the self-healing RAG graph.")
    parser.add_argument("question", help="Question to ask the document store.")
    args = parser.parse_args()
    result = run_pipeline(args.question)
    print(result.get("generation", "I don't know"))


if __name__ == "__main__":
    main()
