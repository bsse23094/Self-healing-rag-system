from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default

    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from exc


def _float_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default

    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {raw_value!r}") from exc


def _bool_env(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default

    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _path_env(name: str, default: str) -> Path:
    raw_value = os.getenv(name, default)
    path = Path(raw_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = os.getenv("GROQ_API_KEY") or None
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chroma_collection_name: str = os.getenv(
        "CHROMA_COLLECTION_NAME", "self_healing_rag"
    )
    chroma_persist_dir: Path = _path_env("CHROMA_PERSIST_DIR", "vectorstore/chroma_db")
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    retrieval_k: int = _int_env("RETRIEVAL_K", 4)
    retrieval_candidate_k: int = _int_env("RETRIEVAL_CANDIDATE_K", 12)
    hybrid_semantic_weight: float = _float_env("HYBRID_SEMANTIC_WEIGHT", 0.75)
    max_chunks_per_source: int = _int_env("MAX_CHUNKS_PER_SOURCE", 2)
    max_retries: int = _int_env("MAX_RETRIES", 2)
    chunk_size: int = _int_env("CHUNK_SIZE", 500)
    chunk_overlap: int = _int_env("CHUNK_OVERLAP", 50)
    auto_ingest_on_startup: bool = _bool_env("AUTO_INGEST_ON_STARTUP", False)
    llm_temperature: float = _float_env("LLM_TEMPERATURE", 0.0)
    llm_max_tokens: int = _int_env("LLM_MAX_TOKENS", 512)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    if settings.retrieval_candidate_k < settings.retrieval_k:
        raise ValueError(
            "RETRIEVAL_CANDIDATE_K must be greater than or equal to RETRIEVAL_K."
        )
    if not 0.0 <= settings.hybrid_semantic_weight <= 1.0:
        raise ValueError("HYBRID_SEMANTIC_WEIGHT must be between 0.0 and 1.0.")
    if settings.max_chunks_per_source < 1:
        raise ValueError("MAX_CHUNKS_PER_SOURCE must be at least 1.")
    if settings.groq_api_key:
        os.environ.setdefault("GROQ_API_KEY", settings.groq_api_key)
    return settings
