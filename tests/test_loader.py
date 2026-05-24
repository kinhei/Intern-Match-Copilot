from pathlib import Path

import pytest

from app.rag.loader import load_document, load_documents


def test_load_markdown_document_includes_content_and_metadata(tmp_path: Path):
    source = tmp_path / "project_notes.md"
    source.write_text("# Project\nBuilt a matching tool.", encoding="utf-8")

    document = load_document(source, source_type="project")

    assert "Built a matching tool." in document.page_content
    assert document.metadata["source_type"] == "project"
    assert document.metadata["filename"] == "project_notes.md"
    assert document.metadata["document_id"] == "project_notes"
    assert document.metadata["role_name"] == ""


def test_load_text_job_document_uses_role_name_from_filename(tmp_path: Path):
    source = tmp_path / "data_analyst_intern.txt"
    source.write_text("Requires SQL and dashboard experience.", encoding="utf-8")

    document = load_document(source, source_type="job")

    assert document.metadata["source_type"] == "job"
    assert document.metadata["role_name"] == "data analyst intern"


def test_load_documents_rejects_unsupported_file_type(tmp_path: Path):
    source = tmp_path / "notes.docx"
    source.write_text("Unsupported for version 1.", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_documents([source], source_type="cv")
