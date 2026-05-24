from langchain_core.documents import Document

from app.rag.splitter import split_documents


def test_split_documents_returns_non_empty_chunks_with_metadata():
    document = Document(
        page_content="alpha beta gamma " * 80,
        metadata={"source_type": "cv", "filename": "resume.md"},
    )

    chunks = split_documents([document], chunk_size=120, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(chunk.metadata["source_type"] == "cv" for chunk in chunks)
    assert all(chunk.metadata["filename"] == "resume.md" for chunk in chunks)


def test_split_documents_adds_chunk_index_metadata():
    document = Document(
        page_content="SQL dashboards stakeholder analysis " * 40,
        metadata={"source_type": "job", "filename": "analyst.txt"},
    )

    chunks = split_documents([document], chunk_size=100, chunk_overlap=10)

    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
