from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from src.config import get_settings
from src.ingestion.embedder import ingest_default_documents_if_empty


@asynccontextmanager
async def lifespan(app: FastAPI):
    if get_settings().auto_ingest_on_startup:
        ingest_default_documents_if_empty()
    yield


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


app = FastAPI(
    title="Self-Healing RAG System",
    description="Corrective RAG API with retrieval, generation, grading, and retry.",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


app.include_router(router)
