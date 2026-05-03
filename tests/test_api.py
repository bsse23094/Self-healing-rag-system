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
