from langchain_chroma import Chroma
from langchain_core.documents import Document


def retrieve_documents(vectorstore: Chroma, query: str, k: int = 6) -> list[Document]:
    """Return the most relevant chunks for a query."""
    if not query.strip():
        raise ValueError("Query must not be empty.")

    return vectorstore.similarity_search(query, k=k)
