from app.graph.builder import build_graph
from app.rag.embeddings import create_embeddings
from app.rag.retriever import retrieve_documents
from app.rag.vectorstore import load_vectorstore
from app.services.llm import create_chat_completion_fn


def build_app_graph():
    """Build a graph connected to the configured local vector store."""
    embeddings = create_embeddings()
    vectorstore = load_vectorstore(embeddings)
    return build_graph(
        lambda query, k: retrieve_documents(vectorstore, query, k),
        chat_fn=create_chat_completion_fn(),
    )


def main() -> None:
    print("Intern Match Copilot is ready. Run: streamlit run app/ui/streamlit_app.py")


if __name__ == "__main__":
    main()
