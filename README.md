# Self-Healing RAG System

A corrective RAG pipeline built with LangGraph, ChromaDB, Groq Llama 3.3, and FastAPI.

The system retrieves context, generates an answer, grades the answer for grounding, rewrites the query when the answer is not grounded, and gives up gracefully after the configured retry limit.

## Project Layout

```text
self-healing-rag/
├── api/
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
├── data/documents/
├── src/
│   ├── ingestion/
│   ├── nodes/
│   ├── graph/
│   ├── config.py
│   └── utils.py
├── tests/
├── vectorstore/chroma_db/
├── .env.example
└── requirements.txt
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq key:

```text
GROQ_API_KEY=your_key_here
```

## Ingest Documents

Place `.txt`, `.md`, or `.pdf` files in `data/documents/`, then run:

```powershell
python -m src.ingestion.embedder --input data/documents --reset
```

## Run API

```powershell
uvicorn api.main:app --reload
```

Health check:

```powershell
curl http://localhost:8000/health
```

Ask a question:

```powershell
curl -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What is the refund policy?\"}"
```

## Run Tests

```powershell
pytest
```
