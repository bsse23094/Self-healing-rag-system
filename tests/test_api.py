from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from api import routes
from api.main import app


class FakeGraph:
    def invoke(self, state):
        return {
            **state,
            "generation": "Refunds are available within 30 days.",
            "grade": "pass",
            "grade_reason": "supported",
            "documents": [
                Document(
                    page_content="Refunds are available within 30 days.",
                    metadata={"source": "sample_policy.txt", "distance": 0.1},
                )
            ],
        }


def test_health_endpoint():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_endpoint(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    client = TestClient(app)

    response = client.post("/query", json={"question": "What is the refund policy?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Refunds are available within 30 days."
    assert payload["status"] == "success"
    assert payload["sources"][0]["metadata"]["source"] == "sample_policy.txt"
