# Self-Healing RAG System

A corrective RAG pipeline built with LangGraph, ChromaDB, Groq Llama 3.3, sentence-transformers, and FastAPI.

The system answers questions from your ingested documents. It retrieves relevant chunks, generates an answer, grades whether the answer is grounded in the retrieved context, rewrites the query when the answer fails, and gives up gracefully after the retry limit.

## Advanced Features

- Hybrid retrieval reranking (semantic similarity + lexical overlap)
- Source diversity controls to prevent over-concentration from a single file
- Retrieval diagnostics with candidate/selected counts and ranking metadata
- Advanced tracing endpoint with per-step execution details
- Direct vector-search debug endpoint for inspection and demos

## What It Does

```text
Documents
-> load .txt / .md / .pdf files
-> split documents into chunks
-> create embedding vectors for each chunk
-> store chunks + vectors in ChromaDB
-> embed the user's question
-> retrieve similar chunks from ChromaDB
-> generate an answer with Groq Llama
-> grade whether the answer is grounded
-> retry with a rewritten query if needed
```

## Project Layout

```text
self-healing-rag/
|-- api/
|   |-- main.py
|   |-- routes.py
|   `-- schemas.py
|-- data/
|   `-- documents/
|-- frontend/
|   |-- index.html
|   |-- styles.css
|   `-- app.js
|-- src/
|   |-- ingestion/
|   |-- nodes/
|   |-- graph/
|   |-- config.py
|   `-- utils.py
|-- tests/
|-- vectorstore/
|   `-- chroma_db/
|-- .env.example
|-- requirements.txt
`-- README.md
```

## Requirements

- Python 3.11 or newer
- Groq API key
- PowerShell terminal

Get a Groq API key from:

```text
https://console.groq.com/keys
```

## PowerShell Setup

Open PowerShell in the project root folder:

```powershell
cd "C:\Users\MUTASIM BILLAH\Desktop\github proj\Self-healing-rag-system"
```

Create a virtual environment if it does not already exist:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

If activation is blocked, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment File

Create `.env` from `.env.example` if `.env` does not exist:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env`:

```powershell
notepad .env
```

Add your Groq key:

```text
GROQ_API_KEY=your_actual_groq_key_here
```

Keep the other defaults unless you need to change them:

```text
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_COLLECTION_NAME=self_healing_rag
CHROMA_PERSIST_DIR=vectorstore/chroma_db
RETRIEVAL_K=4
RETRIEVAL_CANDIDATE_K=12
HYBRID_SEMANTIC_WEIGHT=0.75
MAX_CHUNKS_PER_SOURCE=2
MAX_RETRIES=2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
AUTO_INGEST_ON_STARTUP=false
```

## Add Documents

Place your `.txt`, `.md`, or `.pdf` files inside:

```text
data/documents
```

This project already includes sample knowledge-base files so the API has some general information to retrieve.

## Ingest Documents Into ChromaDB

Run this after adding or changing files in `data/documents`:

```powershell
python -m src.ingestion.embedder --input data/documents --reset
```

What this does:

- Loads supported files from `data/documents`
- Splits them into chunks
- Creates embedding vectors
- Stores chunk text, metadata, and vectors in ChromaDB

## Run The API

Start the FastAPI server:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open the integrated frontend:

```text
http://127.0.0.1:8000/
```

Open API docs in your browser:

```text
http://127.0.0.1:8000/docs
```

The frontend uses the same API server. It can ask questions, show retrieved sources, refresh vector-store status, and trigger document ingestion.

If port `8000` is blocked, use another port:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8001
```

Then open:

```text
http://127.0.0.1:8001/docs
```

Frontend on port `8001`:

```text
http://127.0.0.1:8001/
```

## PowerShell API Checks

Health check:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

Check vector store status:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vectorstore/status"
```

Re-ingest documents through the API:

```powershell
$body = @{ reset = $true } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ingest" -Method Post -ContentType "application/json" -Body $body
```

Ask a question:

```powershell
$body = @{ question = "What is the purpose of this system?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/query" -Method Post -ContentType "application/json" -Body $body
```

Ask about the support policy:

```powershell
$body = @{ question = "What is the refund policy?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/query" -Method Post -ContentType "application/json" -Body $body
```

Advanced query trace:

```powershell
$body = @{ question = "What is the refund policy?" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/query/advanced" -Method Post -ContentType "application/json" -Body $body
```

Debug vector search:

```powershell
$body = @{ query = "refund policy"; top_k = 6 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vectorstore/search" -Method Post -ContentType "application/json" -Body $body
```

## Run Tests

With the virtual environment activated:

```powershell
pytest
```

Or without activating:

```powershell
.\venv\Scripts\python.exe -m pytest
```

## Common Issues

### PowerShell cannot activate the virtual environment

Run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then:

```powershell
.\venv\Scripts\Activate.ps1
```

### Port 8000 is blocked

Use port `8001`:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8001
```

### The model gives weak or generic answers

Add better documents to `data/documents`, then rebuild vectors:

```powershell
python -m src.ingestion.embedder --input data/documents --reset
```

Then confirm the chunk count:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vectorstore/status"
```

### The model says it does not know

That usually means the retrieved documents do not contain enough information. Add more source documents and ingest again.

### Groq key errors

Make sure `.env` contains:

```text
GROQ_API_KEY=your_actual_groq_key_here
```

Restart the API after editing `.env`.

## Useful Endpoints

```text
GET  /health
GET  /
GET  /vectorstore/status
POST /vectorstore/search
POST /ingest
POST /query
POST /query/advanced
GET  /docs
```

## Verification Checklist

1. `.\venv\Scripts\Activate.ps1` shows `(venv)` in the terminal.
2. `python -m pip install -r requirements.txt` finishes successfully.
3. `.env` contains `GROQ_API_KEY`.
4. `python -m src.ingestion.embedder --input data/documents --reset` stores chunks.
5. `python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000` starts the API.
6. `/` opens the integrated frontend.
7. `/vectorstore/status` shows `total_chunks` greater than `0`.
8. `/query` returns an answer and sources.
