from pathlib import Path
import sys
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.graph.builder import build_graph
from app.rag.embeddings import create_embeddings, get_embedding_config
from app.rag.loader import load_documents
from app.rag.retriever import retrieve_documents
from app.rag.splitter import split_documents
from app.rag.vectorstore import create_vectorstore
from app.services.llm import create_chat_completion_fn, get_llm_config

UPLOAD_DIR = Path("data/raw/streamlit_uploads")


def format_answer_title(result: dict) -> str:
    analysis_mode = result.get("analysis_mode", "fallback")
    return f"Answer (Analysis mode: {analysis_mode})"


def format_model_reference(config: dict[str, str]) -> str:
    return (
        f"LLM: {config['llm_provider']} / {config['llm_model']}\n\n"
        f"Embeddings: {config['embedding_provider']} / {config['embedding_model']}"
    )


def format_evidence_heading(index: int, metadata: dict) -> str:
    filename = metadata.get("filename") or "unknown source"
    source_type = metadata.get("source_type") or "unknown type"
    role_name = metadata.get("role_name") or ""
    chunk_index = metadata.get("chunk_index", "unknown")

    parts = [filename, source_type]
    if role_name:
        parts.append(role_name)
    parts.append(f"chunk {chunk_index}")
    return f"Evidence {index} - {' | '.join(parts)}"


def format_ranking_table(rankings: list[dict]) -> list[dict]:
    return [
        {
            "Role": ranking.get("role_name", ""),
            "Fit score": ranking.get("fit_score", 0),
            "Top strengths": "; ".join(ranking.get("top_strengths", [])),
            "Top gaps": "; ".join(ranking.get("top_gaps", [])),
            "Recommendation": ranking.get("recommendation", ""),
        }
        for ranking in rankings
    ]


def format_audit_table(result: dict) -> list[dict]:
    rows = []
    claim_groups = [
        ("Strength", "Supported", result.get("supported_strengths", [])),
        ("Strength", "Needs caution", result.get("unsupported_strengths", [])),
        ("Gap", "Supported", result.get("supported_gaps", [])),
        ("Gap", "Needs caution", result.get("unsupported_gaps", [])),
    ]
    for claim_type, status, claims in claim_groups:
        rows.extend({"Type": claim_type, "Status": status, "Claim": claim} for claim in claims)
    return rows


def format_agent_trace_summary(result: dict) -> dict[str, str]:
    return {
        "Detected intent": result.get("user_intent", "unknown"),
        "Supervisor mode": result.get("supervisor_mode", "unknown"),
        "Planned route": " -> ".join(result.get("agent_plan", [])),
        "Completed agents": " -> ".join(result.get("completed_agents", [])),
        "Supervisor notes": " ".join(result.get("supervisor_notes", [])),
    }


def format_agent_trace_table(agent_trace: list[dict]) -> list[dict]:
    rows = []
    for index, entry in enumerate(agent_trace, start=1):
        rows.append(
            {
                "Step": index,
                "Agent": entry.get("agent", ""),
                "Status": entry.get("status", "routed" if entry.get("agent") == "supervisor" else ""),
                "Next agent": entry.get("next_agent", ""),
                "Mode": entry.get("mode", ""),
                "Intent": entry.get("user_intent", ""),
                "Output keys": "; ".join(entry.get("output_keys", [])),
            }
        )
    return rows


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Intern Match Copilot", layout="wide")
    st.title("Intern Match Copilot")

    st.sidebar.header("Documents")
    st.sidebar.caption(
        format_model_reference({**get_llm_config(), **get_embedding_config()})
    )
    cv_files = st.sidebar.file_uploader(
        "CV files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    project_files = st.sidebar.file_uploader(
        "Project notes", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    job_files = st.sidebar.file_uploader(
        "Internship descriptions", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    if st.sidebar.button("Build document index", type="primary"):
        with st.spinner("Loading, chunking, and embedding documents..."):
            try:
                vectorstore = _build_index(cv_files, project_files, job_files)
            except Exception as error:
                st.error(str(error))
            else:
                st.session_state["vectorstore"] = vectorstore
                st.success("Document index built.")

    query = st.text_input(
        "Ask a question", value="Which internship fits me best and why?"
    )
    selected_role = st.text_input("Optional selected role")

    if st.button("Run match analysis"):
        vectorstore = st.session_state.get("vectorstore")
        if vectorstore is None:
            st.warning("Build the document index first.")
        else:
            chat_fn = create_chat_completion_fn()
            graph = build_graph(
                lambda query_text, k: retrieve_documents(vectorstore, query_text, k),
                chat_fn=chat_fn,
                supervisor_chat_fn=chat_fn,
            )
            result = graph.invoke({"user_query": query, "selected_role": selected_role})
            if result.get("role_rankings"):
                st.subheader("Internship ranking")
                st.table(format_ranking_table(result["role_rankings"]))
            if "evidence_confidence_score" in result:
                st.subheader("Evidence audit")
                st.metric("Evidence confidence", f"{result['evidence_confidence_score']}/100")
                audit_rows = format_audit_table(result)
                if audit_rows:
                    st.table(audit_rows)
                if result.get("audit_notes"):
                    st.caption(" ".join(result["audit_notes"]))
            st.subheader(format_answer_title(result))
            st.markdown(result["final_answer"])

            with st.expander("Agent trace", expanded=False):
                st.json(format_agent_trace_summary(result))
                trace_rows = format_agent_trace_table(result.get("agent_trace", []))
                if trace_rows:
                    st.table(trace_rows)

            with st.expander("Retrieved evidence"):
                for index, chunk in enumerate(result.get("retrieved_chunks", []), start=1):
                    st.markdown(f"**{format_evidence_heading(index, chunk.get('metadata', {}))}**")
                    st.write(chunk.get("page_content", ""))


def _build_index(cv_files, project_files, job_files):
    uploads = [
        *_save_uploads(cv_files, "cv"),
        *_save_uploads(project_files, "project"),
        *_save_uploads(job_files, "job"),
    ]
    if not uploads:
        raise ValueError(
            "Upload at least one CV, project note, or internship description."
        )

    documents = []
    for path, source_type in uploads:
        documents.extend(load_documents([path], source_type=source_type))

    chunks = split_documents(documents)
    embeddings = create_embeddings()
    collection_name = f"intern_match_{uuid4().hex}"
    return create_vectorstore(chunks, embeddings, collection_name=collection_name)


def _save_uploads(uploaded_files, source_type: str) -> list[tuple[Path, str]]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for uploaded_file in uploaded_files or []:
        path = UPLOAD_DIR / uploaded_file.name
        path.write_bytes(uploaded_file.getbuffer())
        saved_paths.append((path, source_type))
    return saved_paths


if __name__ == "__main__":
    main()
