from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def iter_source_files(input_path: str | Path) -> Iterable[Path]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
        return

    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    for file_path in sorted(path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield file_path


def load_text_file(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [
        Document(
            page_content=text,
            metadata={
                "source": str(path),
                "filename": path.name,
                "file_type": path.suffix.lower().lstrip("."),
            },
        )
    ]


def load_pdf_file(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install pypdf to ingest PDF documents.") from exc

    reader = PdfReader(str(path))
    documents: list[Document] = []
    for page_index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "file_type": "pdf",
                    "page": page_index + 1,
                },
            )
        )
    return documents


def load_documents(input_path: str | Path) -> list[Document]:
    documents: list[Document] = []
    for file_path in iter_source_files(input_path):
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            documents.extend(load_pdf_file(file_path))
        else:
            documents.extend(load_text_file(file_path))

    if not documents:
        raise ValueError(
            f"No supported documents found in {input_path}. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    return documents
