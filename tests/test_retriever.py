from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.retriever import retrieve_documents
from app.rag.vectorstore import create_vectorstore


class KeywordEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "sql" in lowered else 0.0,
            1.0 if "react" in lowered else 0.0,
            1.0 if "stakeholder" in lowered else 0.0,
        ]


def test_retrieve_documents_returns_matching_chunks(tmp_path: Path):
    documents = [
        Document(
            page_content="Built SQL dashboards for weekly business reviews.",
            metadata={"source_type": "project", "filename": "projects.md"},
        ),
        Document(
            page_content="Created a React portfolio with reusable components.",
            metadata={"source_type": "project", "filename": "portfolio.md"},
        ),
    ]
    vectorstore = create_vectorstore(
        documents=documents,
        embeddings=KeywordEmbeddings(),
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )

    results = retrieve_documents(vectorstore, "Which experience mentions SQL?", k=1)

    assert len(results) == 1
    assert "SQL dashboards" in results[0].page_content
    assert results[0].metadata["filename"] == "projects.md"
