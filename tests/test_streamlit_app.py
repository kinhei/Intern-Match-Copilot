from app.ui.streamlit_app import (
    format_agent_trace_table,
    format_agent_trace_summary,
    format_audit_table,
    format_answer_title,
    format_evidence_heading,
    format_model_reference,
    format_ranking_table,
)


def test_format_answer_title_includes_analysis_mode():
    assert format_answer_title({"analysis_mode": "llm"}) == "Answer (Analysis mode: llm)"


def test_format_answer_title_defaults_to_fallback_mode():
    assert format_answer_title({}) == "Answer (Analysis mode: fallback)"


def test_format_model_reference_shows_llm_and_embedding_models():
    reference = format_model_reference(
        {
            "llm_provider": "openrouter",
            "llm_model": "openai/gpt-oss-120b",
            "embedding_provider": "openrouter",
            "embedding_model": "nvidia/llama-nemotron-embed-vl-1b-v2:free",
        }
    )

    assert "LLM: openrouter / openai/gpt-oss-120b" in reference
    assert "Embeddings: openrouter / nvidia/llama-nemotron-embed-vl-1b-v2:free" in reference


def test_format_agent_trace_summary_shows_intent_route_and_supervisor_notes():
    summary = format_agent_trace_summary(
        {
            "user_intent": "interview_prep",
            "agent_plan": ["retrieve_candidate_evidence", "analyze_match", "format_response"],
            "completed_agents": ["retrieve_candidate_evidence", "analyze_match", "format_response"],
            "supervisor_mode": "llm",
            "supervisor_notes": ["The user asked for interview preparation."],
        }
    )

    assert summary == {
        "Detected intent": "interview_prep",
        "Supervisor mode": "llm",
        "Planned route": "retrieve_candidate_evidence -> analyze_match -> format_response",
        "Completed agents": "retrieve_candidate_evidence -> analyze_match -> format_response",
        "Supervisor notes": "The user asked for interview preparation.",
    }


def test_format_agent_trace_table_maps_supervisor_and_worker_trace_entries():
    rows = format_agent_trace_table(
        [
            {
                "agent": "supervisor",
                "next_agent": "retrieve_candidate_evidence",
                "mode": "llm",
                "user_intent": "interview_prep",
            },
            {
                "agent": "retrieve_candidate_evidence",
                "status": "completed",
                "output_keys": ["candidate_chunks", "retrieved_chunks"],
            },
        ]
    )

    assert rows == [
        {
            "Step": 1,
            "Agent": "supervisor",
            "Status": "routed",
            "Next agent": "retrieve_candidate_evidence",
            "Mode": "llm",
            "Intent": "interview_prep",
            "Output keys": "",
        },
        {
            "Step": 2,
            "Agent": "retrieve_candidate_evidence",
            "Status": "completed",
            "Next agent": "",
            "Mode": "",
            "Intent": "",
            "Output keys": "candidate_chunks; retrieved_chunks",
        },
    ]


def test_format_audit_table_maps_supported_and_unsupported_claims():
    rows = format_audit_table(
        {
            "supported_strengths": ["SQL dashboards"],
            "unsupported_strengths": ["Executive leadership"],
            "supported_gaps": ["Cloud deployment"],
            "unsupported_gaps": ["Public speaking"],
        }
    )

    assert rows == [
        {"Type": "Strength", "Status": "Supported", "Claim": "SQL dashboards"},
        {"Type": "Strength", "Status": "Needs caution", "Claim": "Executive leadership"},
        {"Type": "Gap", "Status": "Supported", "Claim": "Cloud deployment"},
        {"Type": "Gap", "Status": "Needs caution", "Claim": "Public speaking"},
    ]


def test_format_evidence_heading_uses_chunk_metadata():
    heading = format_evidence_heading(
        1,
        {
            "filename": "ai_engineer.md",
            "source_type": "job",
            "role_name": "AI Engineer Intern",
            "chunk_index": 4,
        },
    )

    assert heading == "Evidence 1 - ai_engineer.md | job | AI Engineer Intern | chunk 4"


def test_format_ranking_table_maps_rankings_to_display_rows():
    rows = format_ranking_table(
        [
            {
                "role_name": "AI Engineer Intern",
                "fit_score": 92,
                "top_strengths": ["RAG evidence", "Python"],
                "top_gaps": ["Cloud deployment"],
                "recommendation": "Prioritize this role.",
            }
        ]
    )

    assert rows == [
        {
            "Role": "AI Engineer Intern",
            "Fit score": 92,
            "Top strengths": "RAG evidence; Python",
            "Top gaps": "Cloud deployment",
            "Recommendation": "Prioritize this role.",
        }
    ]
