import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


DEFAULT_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
DEFAULT_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "intern_match_copilot")


def create_vectorstore(
    documents: list[Document],
    embeddings: Embeddings,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Create or append to a persisted Chroma vector store."""
    if not documents:
        raise ValueError("Cannot create a vector store with no documents.")

    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )


def load_vectorstore(
    embeddings: Embeddings,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Load an existing Chroma vector store."""
    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
