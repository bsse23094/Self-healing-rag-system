from __future__ import annotations

from langchain_core.documents import Document

from src.nodes import generate, grade, retrieve, rewrite


class FakeResponse:
    def __init__(self, content: str):
        self.content = content


class FakeLLM:
    def __init__(self, content: str):
        self.content = content
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> FakeResponse:
        self.prompts.append(prompt)
        return FakeResponse(self.content)


def test_generate_uses_retrieved_context(monkeypatch):
    fake_llm = FakeLLM("Refunds are available within 30 days.")
    monkeypatch.setattr(generate, "get_llm", lambda: fake_llm)

    result = generate.run(
        {
            "query": "What is the refund policy?",
            "documents": [Document(page_content="Refunds are available within 30 days.")],
        }
    )

    assert result["generation"] == "Refunds are available within 30 days."
    assert "Use ONLY the following context" in fake_llm.prompts[0]
    assert "What is the refund policy?" in fake_llm.prompts[0]


def test_generate_without_documents_skips_llm(monkeypatch):
    monkeypatch.setattr(
        generate,
        "get_llm",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )

    assert generate.run({"query": "Unknown?", "documents": []}) == {
        "generation": "I don't have enough information."
    }


def test_grade_parses_grounded_yes(monkeypatch):
    fake_llm = FakeLLM('{"score": "yes", "reason": "Answer is supported."}')
    monkeypatch.setattr(grade, "get_llm", lambda: fake_llm)

    result = grade.run(
        {
            "documents": [Document(page_content="Refunds are available within 30 days.")],
            "generation": "Refunds are available within 30 days.",
        }
    )

    assert result == {"grade": "pass", "grade_reason": "Answer is supported."}


def test_grade_fails_without_documents():
    result = grade.run({"documents": [], "generation": "Anything"})

    assert result["grade"] == "fail"
    assert "No documents" in result["grade_reason"]


def test_rewrite_increments_retry_count(monkeypatch):
    fake_llm = FakeLLM("What is the documented refund window?")
    monkeypatch.setattr(rewrite, "get_llm", lambda: fake_llm)

    result = rewrite.run({"query": "Refund?", "retry_count": 1})

    assert result["query"] == "What is the documented refund window?"
    assert result["retry_count"] == 2
    assert result["rewrite_history"] == ["What is the documented refund window?"]


def test_retrieve_builds_documents(monkeypatch):
    class FakeCollection:
        def count(self):
            return 1

        def query(self, **kwargs):
            assert kwargs["query_embeddings"] == [[0.1, 0.2, 0.3]]
            return {
                "documents": [["Refunds are available within 30 days."]],
                "metadatas": [[{"source": "sample.txt"}]],
                "distances": [[0.12]],
            }

    monkeypatch.setattr(retrieve, "get_collection", lambda settings=None: FakeCollection())
    monkeypatch.setattr(retrieve, "embed_query", lambda query, settings=None: [0.1, 0.2, 0.3])

    result = retrieve.run({"query": "refund policy"})

    assert len(result["documents"]) == 1
    assert result["documents"][0].page_content == "Refunds are available within 30 days."
    assert result["documents"][0].metadata["distance"] == 0.12
    assert result["documents"][0].metadata["combined_score"] > 0
    assert result["retrieval_stats"]["selected_count"] == 1
