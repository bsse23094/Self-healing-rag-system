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
            "retrieval_stats": {"candidate_count": 6, "selected_count": 2},
            "trace": {"steps": [{"node": "retrieve", "status": "ok", "duration_ms": 1.2}]},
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


def test_frontend_root_serves_html():
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "Document Grounded Assistant" in response.text


def test_frontend_static_asset_serves_css():
    client = TestClient(app)

    response = client.get("/static/styles.css")

    assert response.status_code == 200
    assert ".workspace" in response.text


def test_query_endpoint(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    client = TestClient(app)

    response = client.post("/query", json={"question": "What is the refund policy?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Refunds are available within 30 days."
    assert payload["status"] == "success"
    assert payload["sources"][0]["metadata"]["source"] == "sample_policy.txt"


def test_query_advanced_endpoint(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: FakeGraph())
    client = TestClient(app)

    response = client.post("/query/advanced", json={"question": "What is the refund policy?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Refunds are available within 30 days."
    assert payload["trace"]["termination"] == "success"
    assert payload["trace"]["steps"][0]["node"] == "retrieve"


def test_vectorstore_status_endpoint(monkeypatch):
    monkeypatch.setattr(
        routes,
        "vectorstore_status",
        lambda: {
            "collection": "test_collection",
            "total_chunks": 3,
            "persist_dir": "vectorstore/chroma_db",
            "documents_dir": "data/documents",
        },
    )
    client = TestClient(app)

    response = client.get("/vectorstore/status")

    assert response.status_code == 200
    assert response.json()["total_chunks"] == 3


def test_vectorstore_search_endpoint(monkeypatch):
    monkeypatch.setattr(
        routes,
        "search_documents",
        lambda query, top_k=6: {
            "documents": [
                Document(
                    page_content="Refunds are available within 30 days.",
                    metadata={"source": "sample_policy.txt", "distance": 0.17},
                )
            ],
            "retrieval_stats": {
                "strategy": "hybrid-semantic-lexical",
                "candidate_count": 6,
                "selected_count": 1,
            },
        },
    )
    client = TestClient(app)

    response = client.post(
        "/vectorstore/search",
        json={"query": "refund policy", "top_k": 5},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["strategy"] == "hybrid-semantic-lexical"
    assert payload["results"][0]["metadata"]["source"] == "sample_policy.txt"


def test_ingest_endpoint(monkeypatch):
    monkeypatch.setattr(
        routes,
        "ingest_path",
        lambda input_path, reset=False: {
            "raw_documents": 1,
            "chunks": 2,
            "inserted": 2,
            "collection": "test_collection",
            "total_chunks": 2,
        },
    )
    client = TestClient(app)

    response = client.post("/ingest", json={"input_path": "data/documents", "reset": True})

    assert response.status_code == 200
    assert response.json()["inserted"] == 2
