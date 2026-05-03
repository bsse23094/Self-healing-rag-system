from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from langchain_core.documents import Document


def clean_metadata(metadata: dict[str, Any] | None) -> dict[str, str | int | float | bool]:
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, str | int | float | bool):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


def format_documents(documents: Iterable[Document]) -> str:
    blocks: list[str] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        source = metadata.get("source") or metadata.get("filename") or "unknown"
        page = metadata.get("page")
        source_label = f"{source}, page {page}" if page is not None else str(source)
        blocks.append(
            f"[Document {index} | source: {source_label}]\n{document.page_content}"
        )
    return "\n\n".join(blocks)


def parse_json_object(raw_text: str) -> dict[str, Any]:
    try:
        value = json.loads(raw_text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}


def truncate_text(text: str, max_chars: int = 500) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def document_to_source(document: Document, max_chars: int = 500) -> dict[str, Any]:
    metadata = clean_metadata(document.metadata)
    return {
        "content": truncate_text(document.page_content, max_chars=max_chars),
        "metadata": metadata,
        "score": metadata.get("distance"),
    }


def relative_to_project(path: str | Path, project_root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(project_root))
    except ValueError:
        return str(path)
