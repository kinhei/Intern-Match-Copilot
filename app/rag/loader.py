from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_document(path: str | Path, source_type: str, role_name: str = "") -> Document:
    """Load one supported file into a LangChain Document with app metadata."""
    file_path = Path(path)
    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    if extension == ".pdf":
        content = _read_pdf(file_path)
    else:
        content = file_path.read_text(encoding="utf-8")

    cleaned_content = _normalize_text(content)

    resolved_role_name = role_name
    if source_type == "job" and not resolved_role_name:
        resolved_role_name = _role_name_from_filename(file_path)

    return Document(
        page_content=cleaned_content,
        metadata={
            "source_type": source_type,
            "filename": file_path.name,
            "source_path": str(file_path),
            "document_id": file_path.stem,
            "role_name": resolved_role_name,
        },
    )


def load_documents(paths: Iterable[str | Path], source_type: str) -> list[Document]:
    """Load many files with the same source category."""
    return [load_document(path, source_type=source_type) for path in paths]


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    page_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(page_text)


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _role_name_from_filename(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ").strip().lower()
