# 🧠 Self-Healing RAG System — Complete Architecture & Build Plan

> **Team:** Ahmed & Saram  
> **Stack:** LangGraph · ChromaDB · Groq (Llama 3.3) · FastAPI · Python 3.11+  
> **Pattern:** Corrective RAG (CRAG) with retry loop & grounding verification

---

## 📐 System Overview

This is a **Corrective / Self-Healing RAG** pipeline — an agentic loop that:
1. Retrieves relevant context from a vector store
2. Generates an answer using an LLM
3. **Grades its own answer** for hallucination / grounding
4. If bad → **rewrites the query** and retries (max 2 times)
5. If still bad after retries → gracefully gives up

The key differentiator from vanilla RAG: the system **knows when it doesn't know**, and actively tries to fix itself before failing.

---

## 🗺️ Full Architecture (A → Z)

```
┌─────────────────────────────────────────────────────────────┐
│                     OFFLINE PHASE                           │
│  Documents → Chunker → Embedder → ChromaDB (Vector Store)  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     ONLINE PHASE (LangGraph)                │
│                                                             │
│  User Query                                                 │
│      │                                                      │
│      ▼                                                      │
│  [Node 1] Retrieve — ChromaDB similarity search             │
│      │                                                      │
│      ▼                                                      │
│  [Node 2] Generate — Groq Llama 3.3 + retrieved context     │
│      │                                                      │
│      ▼                                                      │
│  [Node 3] Grade — LLM checks: Is answer grounded?           │
│      │                                                      │
│    ┌─┴──────────────────────────────┐                       │
│  PASS                             FAIL                      │
│    │                               │                        │
│    ▼                               ▼                        │
│  Return Answer            [Node 4] Rewrite Query            │
│                                    │                        │
│                            [Check] retry_count < 2?         │
│                               YES ──────► back to Retrieve  │
│                               NO                            │
│                               │                             │
│                               ▼                             │
│                         Give Up Response                    │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     API LAYER                               │
│              FastAPI — REST endpoint /query                  │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧩 Node-by-Node Deep Dive

### Node 1 — Retrieve (ChromaDB Search)

**What it does:**  
Takes the current query string → converts to embedding → searches ChromaDB for top-k most similar document chunks.

**Implementation details:**
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (or OpenAI `text-embedding-3-small`)
- ChromaDB collection: persistent local store
- Top-k: 4–5 chunks retrieved
- Returns: list of `(document_chunk, metadata, similarity_score)`

**State input:** `{ query: str, retry_count: int }`  
**State output:** `{ documents: List[Document] }`

---

### Node 2 — Generate (Groq Llama 3.3)

**What it does:**  
Combines retrieved documents + query into a prompt → calls Groq API (Llama 3.3 70B) → returns generated answer.

**Prompt template:**
```
You are a helpful assistant. Use ONLY the following context to answer the question.
If the context does not contain the answer, say "I don't have enough information."

Context:
{retrieved_chunks}

Question: {query}

Answer:
```

**Implementation details:**
- Model: `llama-3.3-70b-versatile` via Groq API
- Temperature: 0 (deterministic for grading)
- Max tokens: 512

**State input:** `{ query, documents }`  
**State output:** `{ generation: str }`

---

### Node 3 — Grade (Hallucination Check)

**What it does:**  
The most critical node — uses a **separate LLM call** to evaluate whether the generated answer is actually grounded in the retrieved documents.

**Grading prompt:**
```
You are a grader checking if an LLM answer is grounded in the provided documents.

Documents:
{documents}

Generated Answer:
{generation}

Does the answer use ONLY information from the documents?
Respond with JSON: { "score": "yes" | "no", "reason": "..." }
```

**Decision logic:**
- `score == "yes"` → PASS → return answer
- `score == "no"` → FAIL → go to Rewrite node

**State input:** `{ documents, generation }`  
**State output:** `{ grade: "pass" | "fail" }`

---

### Node 4 — Rewrite (Query Rephrasing)

**What it does:**  
Uses LLM to semantically rewrite/rephrase the original query to try a different angle for retrieval.

**Rewrite prompt:**
```
The following question failed to get a grounded answer from the document store.
Rewrite it to be more specific, use different keywords, or decompose it.

Original question: {query}

Rewritten question (return ONLY the question, nothing else):
```

**State input:** `{ query, retry_count }`  
**State output:** `{ query: str (rewritten), retry_count: int + 1 }`

---

### Retry Gate — `retry_count < 2`

**Logic:**
```python
if state["retry_count"] < 2:
    return "retrieve"   # loop back
else:
    return "give_up"    # terminal node
```

This gives the system **2 full retry attempts** before giving up.

---

### Terminal Nodes

| Terminal | Condition | Response |
|----------|-----------|----------|
| ✅ Return Answer | Grade == PASS | `{ answer: generation, source_docs: [...] }` |
| 🔥 Give Up | retry_count >= 2 | `{ answer: "I don't know", reason: "max retries exceeded" }` |

---

## 🏗️ Project Structure

```
self-healing-rag/
│
├── README.md
├── requirements.txt
├── .env                          # API keys
├── .gitignore
│
├── data/
│   └── documents/                # Raw source documents (.pdf, .txt, .md)
│
├── vectorstore/
│   └── chroma_db/                # Persistent ChromaDB storage
│
├── src/
│   ├── __init__.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── loader.py             # Document loading (PDF, TXT, etc.)
│   │   ├── chunker.py            # Text splitting logic
│   │   └── embedder.py           # Embedding + ChromaDB insert
│   │
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── retrieve.py           # Node 1: ChromaDB retrieval
│   │   ├── generate.py           # Node 2: Groq generation
│   │   ├── grade.py              # Node 3: Grounding grader
│   │   └── rewrite.py            # Node 4: Query rewriter
│   │
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py              # LangGraph state schema
│   │   ├── builder.py            # Graph construction & edges
│   │   └── router.py             # Conditional edge logic
│   │
│   ├── config.py                 # All constants, model names, thresholds
│   └── utils.py                  # Shared helpers
│
├── api/
│   ├── __init__.py
│   ├── main.py                   # FastAPI app
│   ├── routes.py                 # /query endpoint
│   └── schemas.py                # Pydantic request/response models
│
└── tests/
    ├── test_nodes.py
    ├── test_graph.py
    └── test_api.py
```

---

## ⚙️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Orchestration | LangGraph | State machine for the RAG loop |
| Vector Store | ChromaDB | Storing & searching embeddings |
| LLM (Generation) | Groq — Llama 3.3 70B | Fast, free-tier inference |
| LLM (Grading/Rewriting) | Groq — Llama 3.3 70B | Same model, different prompts |
| Embeddings | sentence-transformers | Local embedding, no API cost |
| API Layer | FastAPI | Expose as REST service |
| Env Management | python-dotenv | API key handling |
| Testing | pytest | Unit + integration tests |

---

## 🔄 LangGraph State Schema

```python
# src/graph/state.py

from typing import TypedDict, List, Annotated
from langchain_core.documents import Document
import operator

class RAGState(TypedDict):
    query: str                          # Current query (may be rewritten)
    original_query: str                 # Preserved original
    documents: List[Document]           # Retrieved chunks
    generation: str                     # LLM-generated answer
    grade: str                          # "pass" or "fail"
    retry_count: int                    # 0, 1, or 2
    give_up: bool                       # Terminal flag
```

---

## 🔌 Graph Construction

```python
# src/graph/builder.py

from langgraph.graph import StateGraph, END
from .state import RAGState
from .router import grade_router, retry_router
from src.nodes import retrieve, generate, grade, rewrite

def build_graph():
    graph = StateGraph(RAGState)

    # Add nodes
    graph.add_node("retrieve",  retrieve.run)
    graph.add_node("generate",  generate.run)
    graph.add_node("grade",     grade.run)
    graph.add_node("rewrite",   rewrite.run)
    graph.add_node("give_up",   lambda s: {**s, "give_up": True})

    # Edges
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "grade")

    # Conditional: PASS → END, FAIL → rewrite
    graph.add_conditional_edges("grade", grade_router, {
        "pass":   END,
        "fail":  "rewrite"
    })

    # Conditional: retry_count < 2 → retrieve, else → give_up
    graph.add_conditional_edges("rewrite", retry_router, {
        "retrieve": "retrieve",
        "give_up":  "give_up"
    })

    graph.add_edge("give_up", END)

    return graph.compile()
```

---

## 📦 Installation & Setup

```bash
# 1. Clone repo
git clone https://github.com/your-org/self-healing-rag
cd self-healing-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# → Add your GROQ_API_KEY

# 5. Ingest documents
python -m src.ingestion.embedder --input data/documents/

# 6. Run the API
uvicorn api.main:app --reload

# 7. Test it
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

---

## 📋 requirements.txt

```
langchain==0.2.x
langgraph==0.1.x
langchain-groq
langchain-community
chromadb
sentence-transformers
fastapi
uvicorn[standard]
pydantic
python-dotenv
pypdf
pytest
httpx
```

---

## 🗓️ Build Plan & Task Division

### Sprint 1 — Foundation (Days 1–2)

| Task | Owner | Details |
|------|-------|---------|
| Repo setup, folder structure, `.env`, `config.py` | **Ahmed** | Init git, create all folders, base config |
| `requirements.txt` + venv working | **Ahmed** | Pin versions, test installs |
| ChromaDB setup + persistent client | **Saram** | Test local persistence |
| Groq API integration test | **Saram** | Basic call to Llama 3.3 works |

---

### Sprint 2 — Ingestion Pipeline (Days 2–3)

| Task | Owner | Details |
|------|-------|---------|
| `loader.py` — PDF + TXT document loading | **Ahmed** | Use `PyPDFLoader`, `TextLoader` |
| `chunker.py` — `RecursiveCharacterTextSplitter` | **Ahmed** | chunk_size=500, overlap=50 |
| `embedder.py` — embed + insert into ChromaDB | **Ahmed** | `all-MiniLM-L6-v2` model |
| Test ingestion end-to-end with sample docs | **Saram** | Verify ChromaDB has chunks |

---

### Sprint 3 — Core Nodes (Days 3–5)

| Task | Owner | Details |
|------|-------|---------|
| `state.py` — LangGraph TypedDict | **Ahmed** | Define all state fields |
| `retrieve.py` — Node 1 | **Ahmed** | ChromaDB similarity search, top-k=4 |
| `generate.py` — Node 2 | **Ahmed** | Groq call, prompt template, parse output |
| `grade.py` — Node 3 | **Saram** | LLM grader, JSON output parsing |
| `rewrite.py` — Node 4 | **Saram** | LLM rewriter, return new query string |
| `router.py` — conditional edge logic | **Saram** | `grade_router` + `retry_router` functions |

---

### Sprint 4 — Graph Assembly (Day 5–6)

| Task | Owner | Details |
|------|-------|---------|
| `builder.py` — wire all nodes + edges | **Ahmed** | Full LangGraph compile |
| Manual end-to-end test via Python script | **Both** | `python -m src.graph.builder` smoke test |
| Debug retry loop behavior | **Both** | Test with bad query that triggers rewrites |

---

### Sprint 5 — API Layer (Day 6–7)

| Task | Owner | Details |
|------|-------|---------|
| `schemas.py` — Pydantic models | **Saram** | `QueryRequest`, `QueryResponse` |
| `routes.py` — `/query` POST endpoint | **Saram** | Call compiled graph, return response |
| `main.py` — FastAPI app setup | **Saram** | CORS, lifespan, include router |
| API manual test with `curl` / Postman | **Ahmed** | Verify responses |

---

### Sprint 6 — Testing & Polish (Day 7–8)

| Task | Owner | Details |
|------|-------|---------|
| `test_nodes.py` — unit tests per node | **Ahmed** | Mock ChromaDB + Groq calls |
| `test_graph.py` — integration test full loop | **Ahmed** | Assert retry logic triggers |
| `test_api.py` — FastAPI test client | **Saram** | Use `httpx.AsyncClient` |
| Final README polish + demo video | **Saram** | Document all env vars, setup steps |

---

## 📊 Decision Flow (Pseudocode)

```python
def run_pipeline(user_question: str) -> dict:
    state = {
        "query": user_question,
        "original_query": user_question,
        "retry_count": 0,
        "give_up": False
    }

    while True:
        # Node 1
        state["documents"] = retrieve(state["query"])

        # Node 2
        state["generation"] = generate(state["query"], state["documents"])

        # Node 3
        state["grade"] = grade(state["documents"], state["generation"])

        if state["grade"] == "pass":
            return { "answer": state["generation"], "status": "success" }

        # Node 4
        state["query"] = rewrite(state["query"])
        state["retry_count"] += 1

        if state["retry_count"] >= 2:
            return { "answer": "I don't know", "status": "give_up" }
```

---

## 🔑 Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Orchestration | LangGraph over raw loop | Clean state machine, easy to extend |
| Grader model | Same Groq model (Llama 3.3) | Simplicity; can swap to smaller model |
| Max retries | 2 | Balance between correctness and latency |
| Embeddings | Local sentence-transformers | No API cost, runs offline |
| ChromaDB | Local persistent | Zero infra overhead for MVP |
| Grader output | Structured JSON | Reliable parsing vs freeform text |

---

## 🚀 Extensions (Post-MVP)

- [ ] **Web search fallback** — if ChromaDB fails all retries, search the web
- [ ] **Answer confidence score** — return grade reason in API response
- [ ] **Multi-document source tracking** — cite which chunks were used
- [ ] **Streaming API** — stream tokens via SSE
- [ ] **Evaluation harness** — RAGAS metrics (faithfulness, answer relevance)
- [ ] **UI** — Streamlit or Next.js chat interface
- [ ] **Docker** — containerize for deployment

---

## 👥 Responsibility Summary

| Module | Ahmed | Saram |
|--------|-------|-------|
| Repo/config setup | ✅ | |
| Ingestion pipeline | ✅ | |
| Retrieve node | ✅ | |
| Generate node | ✅ | |
| LangGraph state + builder | ✅ | |
| Grade node | | ✅ |
| Rewrite node | | ✅ |
| Router logic | | ✅ |
| FastAPI layer | | ✅ |
| Unit tests | ✅ | |
| API tests | | ✅ |
| Final README | | ✅ |

---

*Built with LangGraph + ChromaDB + Groq · Self-Healing RAG Pattern*
