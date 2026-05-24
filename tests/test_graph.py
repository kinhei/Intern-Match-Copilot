from langchain_core.documents import Document

from app.graph.builder import build_graph
from app.graph.nodes import (
    generate_actions,
    make_analyze_match_node,
    make_audit_evidence_node,
    make_rank_roles_node,
    make_revise_match_node,
    make_retrieve_candidate_evidence_node,
    make_generate_actions_node,
    make_retrieve_job_requirements_node,
    make_retrieve_evidence_node,
)


def test_retrieve_evidence_node_adds_chunks_and_snippets():
    def fake_retrieve(query: str, k: int):
        return [
            Document(
                page_content=f"SQL evidence for {query}",
                metadata={"filename": "projects.md", "source_type": "project"},
            )
        ]

    node = make_retrieve_evidence_node(fake_retrieve, k=1)

    updates = node({"user_query": "data analyst role"})

    assert updates["evidence_snippets"] == ["SQL evidence for data analyst role"]
    assert updates["retrieved_chunks"][0]["metadata"]["filename"] == "projects.md"


def test_retrieve_candidate_evidence_node_only_keeps_cv_and_project_chunks():
    def fake_retrieve(query: str, k: int):
        return [
            Document("CV Python evidence", metadata={"filename": "cv.pdf", "source_type": "cv"}),
            Document("Project RAG evidence", metadata={"filename": "projects.md", "source_type": "project"}),
            Document("Job requirements", metadata={"filename": "job.md", "source_type": "job"}),
        ]

    node = make_retrieve_candidate_evidence_node(fake_retrieve, k=3)
    updates = node({"user_query": "Which internship fits me?"})

    assert updates["candidate_evidence_snippets"] == ["CV Python evidence", "Project RAG evidence"]
    assert [chunk["metadata"]["source_type"] for chunk in updates["candidate_chunks"]] == ["cv", "project"]


def test_retrieve_job_requirements_node_only_keeps_job_chunks():
    def fake_retrieve(query: str, k: int):
        return [
            Document("CV Python evidence", metadata={"filename": "cv.pdf", "source_type": "cv"}),
            Document("AI Engineer requirements", metadata={"filename": "ai.md", "source_type": "job"}),
        ]

    node = make_retrieve_job_requirements_node(fake_retrieve, k=2)
    updates = node({"user_query": "Which internship fits me?", "selected_role": "AI Engineer Intern"})

    assert updates["job_requirement_snippets"] == ["AI Engineer requirements"]
    assert [chunk["metadata"]["source_type"] for chunk in updates["job_chunks"]] == ["job"]


def test_rank_roles_node_returns_sorted_role_rankings_with_chat_function():
    def fake_chat(prompt: str):
        if "AI Engineer Intern" in prompt:
            return """
            {
              "fit_score": 92,
              "strengths": ["RAG evidence"],
              "gaps": ["Cloud deployment"],
              "recommendation": "Prioritize this role."
            }
            """
        if "Marketing Analytics Intern" in prompt:
            return """
            {
              "fit_score": 74,
              "strengths": ["Analytics evidence"],
              "gaps": ["Marketing domain depth"],
              "recommendation": "Apply as a backup."
            }
            """
        raise AssertionError("Unexpected ranking prompt")

    node = make_rank_roles_node(fake_chat)
    updates = node(
        {
            "candidate_evidence_snippets": ["Built a LangGraph RAG app."],
            "job_chunks": [
                {
                    "page_content": "Build RAG systems with LangGraph.",
                    "metadata": {
                        "filename": "ai_engineer.md",
                        "source_type": "job",
                        "role_name": "AI Engineer Intern",
                    },
                },
                {
                    "page_content": "Analyze campaign performance.",
                    "metadata": {
                        "filename": "marketing.md",
                        "source_type": "job",
                        "role_name": "Marketing Analytics Intern",
                    },
                },
            ],
        }
    )

    assert [ranking["role_name"] for ranking in updates["role_rankings"]] == [
        "AI Engineer Intern",
        "Marketing Analytics Intern",
    ]
    assert [ranking["fit_score"] for ranking in updates["role_rankings"]] == [92, 74]
    assert updates["role_rankings"][0]["top_strengths"] == ["RAG evidence"]
    assert updates["role_rankings"][0]["top_gaps"] == ["Cloud deployment"]


def test_rank_roles_node_returns_empty_rankings_when_no_job_chunks():
    node = make_rank_roles_node()
    updates = node({"candidate_evidence_snippets": ["Built a RAG app."]})

    assert updates["role_rankings"] == []


def test_generate_actions_uses_gaps_to_create_next_steps():
    updates = generate_actions(
        {
            "gaps": ["No evidence of A/B testing"],
            "recommendation": "Apply after tailoring your CV.",
        }
    )

    assert "Add evidence for No evidence of A/B testing." in updates["next_steps"]
    assert updates["recommendation"] == "Apply after tailoring your CV."


def test_generate_actions_node_uses_chat_function_when_available():
    def fake_chat(prompt: str):
        assert "Selected role" in prompt
        assert "Fit score: 82" in prompt
        assert "SQL dashboards" in prompt
        return """
        {
          "next_steps": ["Add a dashboard impact metric to the CV."],
          "cv_summary_rewrite": "Analytics intern candidate with SQL dashboard evidence.",
          "outreach_message": "Hi, I built SQL dashboards and would love to discuss this analytics internship.",
          "interview_questions": ["How did your dashboard change stakeholder decisions?"]
        }
        """

    node = make_generate_actions_node(fake_chat)
    updates = node(
        {
            "selected_role": "Data analyst intern",
            "fit_score": 82,
            "strengths": ["SQL dashboards"],
            "gaps": ["Experimentation"],
            "recommendation": "Apply after tailoring your CV.",
            "evidence_snippets": ["Built SQL dashboards for stakeholder reporting."],
        }
    )

    assert updates["next_steps"] == ["Add a dashboard impact metric to the CV."]
    assert updates["cv_summary_rewrite"].startswith("Analytics intern candidate")
    assert "SQL dashboards" in updates["outreach_message"]
    assert updates["interview_questions"] == ["How did your dashboard change stakeholder decisions?"]


def test_generate_actions_node_falls_back_for_invalid_chat_response():
    def fake_chat(prompt: str):
        return "not json"

    node = make_generate_actions_node(fake_chat)
    updates = node(
        {
            "gaps": ["Experimentation"],
            "recommendation": "Apply after tailoring your CV.",
        }
    )

    assert updates["next_steps"] == ["Add evidence for Experimentation."]
    assert updates["cv_summary_rewrite"] == "Highlight the most relevant project evidence for this internship."


def test_analyze_match_node_uses_chat_function_when_available():
    def fake_chat(prompt: str):
        assert "Candidate evidence" in prompt
        assert "Job requirements" in prompt
        return """
        {
          "fit_score": 91,
          "strengths": ["RAG and LangGraph evidence"],
          "gaps": ["No deployment evidence"],
          "recommendation": "Apply to the AI engineer internship."
        }
        """

    node = make_analyze_match_node(fake_chat)
    updates = node(
        {
            "user_query": "Which role fits me?",
            "candidate_evidence_snippets": ["Built a LangGraph RAG app with Chroma retrieval."],
            "job_requirement_snippets": ["Build retrieval-augmented generation systems."],
        }
    )

    assert updates["fit_score"] == 91
    assert updates["strengths"] == ["RAG and LangGraph evidence"]


def test_analyze_match_node_marks_successful_llm_analysis_mode():
    def fake_chat(prompt: str):
        return """
        {
          "fit_score": 88,
          "strengths": ["SQL analytics evidence"],
          "gaps": ["No monitoring evidence"],
          "recommendation": "Apply after adding production notes."
        }
        """

    node = make_analyze_match_node(fake_chat)
    updates = node(
        {
            "user_query": "Which role fits me?",
            "evidence_snippets": ["Built SQL dashboards for analytics stakeholders."],
        }
    )

    assert updates["analysis_mode"] == "llm"
    assert updates["analysis_error"] == ""


def test_analyze_match_node_marks_invalid_llm_response_as_fallback():
    def fake_chat(prompt: str):
        return "not json"

    node = make_analyze_match_node(fake_chat)
    updates = node(
        {
            "user_query": "Which role fits me?",
            "evidence_snippets": ["Built SQL dashboards for analytics stakeholders."],
        }
    )

    assert updates["analysis_mode"] == "fallback"
    assert "JSON object" in updates["analysis_error"]
    assert updates["fit_score"] > 0


def test_audit_evidence_node_uses_chat_function_when_available():
    def fake_chat(prompt: str):
        assert "Evidence Auditor Agent" in prompt
        assert "RAG pipeline experience" in prompt
        assert "Strong Python programming" in prompt
        assert "Candidate evidence" in prompt
        assert "Job requirements" in prompt
        return """
        {
          "supported_strengths": ["RAG pipeline experience"],
          "unsupported_strengths": ["Strong Python programming"],
          "supported_gaps": ["No deployment evidence"],
          "unsupported_gaps": [],
          "audit_notes": ["Python is plausible, but not directly stated in retrieved evidence."],
          "evidence_confidence_score": 86
        }
        """

    node = make_audit_evidence_node(fake_chat)
    updates = node(
        {
            "strengths": ["RAG pipeline experience", "Strong Python programming"],
            "gaps": ["No deployment evidence"],
            "recommendation": "Apply after adding deployment notes.",
            "candidate_evidence_snippets": ["Built a LangGraph RAG pipeline with Chroma retrieval."],
            "job_requirement_snippets": ["Deploy and monitor AI systems."],
        }
    )

    assert updates["supported_strengths"] == ["RAG pipeline experience"]
    assert updates["unsupported_strengths"] == ["Strong Python programming"]
    assert updates["supported_gaps"] == ["No deployment evidence"]
    assert updates["evidence_confidence_score"] == 86


def test_audit_evidence_node_falls_back_for_invalid_chat_response():
    def fake_chat(prompt: str):
        return "not json"

    node = make_audit_evidence_node(fake_chat)
    updates = node(
        {
            "strengths": ["SQL dashboards", "Executive leadership"],
            "gaps": ["cloud deployment"],
            "candidate_evidence_snippets": ["Built SQL dashboards for stakeholder reporting."],
            "job_requirement_snippets": ["Role asks for dashboard reporting and cloud deployment."],
        }
    )

    assert updates["supported_strengths"] == ["SQL dashboards"]
    assert updates["unsupported_strengths"] == ["Executive leadership"]
    assert updates["supported_gaps"] == ["cloud deployment"]
    assert updates["evidence_confidence_score"] > 0
    assert "Fallback audit" in updates["audit_notes"][0]


def test_audit_evidence_node_returns_low_confidence_without_evidence():
    node = make_audit_evidence_node()
    updates = node(
        {
            "strengths": ["RAG pipeline experience"],
            "gaps": ["No deployment evidence"],
        }
    )

    assert updates["supported_strengths"] == []
    assert updates["unsupported_strengths"] == ["RAG pipeline experience"]
    assert updates["unsupported_gaps"] == ["No deployment evidence"]
    assert updates["evidence_confidence_score"] == 0


def test_revise_match_node_removes_unsupported_claims_with_fallback_logic():
    node = make_revise_match_node()
    updates = node(
        {
            "strengths": ["RAG evidence", "Executive leadership"],
            "gaps": ["cloud deployment"],
            "recommendation": "Apply strongly because of leadership.",
            "supported_strengths": ["RAG evidence"],
            "unsupported_strengths": ["Executive leadership"],
            "supported_gaps": ["cloud deployment"],
            "unsupported_gaps": [],
            "revision_count": 0,
        }
    )

    assert updates["strengths"] == ["RAG evidence"]
    assert updates["gaps"] == ["cloud deployment"]
    assert updates["revision_count"] == 1
    assert "Removed unsupported claims" in updates["revision_notes"][-1]


def test_build_graph_runs_linear_workflow_with_fake_retrieval():
    def fake_retrieve(query: str, k: int):
        return [
            Document(
                page_content="Candidate built SQL dashboards for stakeholder reporting.",
                metadata={"filename": "projects.md", "source_type": "project"},
            )
        ]

    graph = build_graph(retrieve_fn=fake_retrieve)
    result = graph.invoke({"user_query": "Which internship fits me best?"})

    assert result["fit_score"] > 0
    assert "final_answer" in result
    assert result["candidate_evidence_snippets"]
    assert result["job_requirement_snippets"] == []


def test_build_graph_passes_chat_function_to_action_generation():
    def fake_retrieve(query: str, k: int):
        return [
            Document(
                page_content="Candidate built SQL dashboards for stakeholder reporting.",
                metadata={"filename": "projects.md", "source_type": "project"},
            )
        ]

    def fake_chat(prompt: str):
        if "Return only valid JSON with this shape" in prompt and "fit_score" in prompt:
            return """
            {
              "fit_score": 84,
              "strengths": ["SQL dashboard evidence"],
              "gaps": ["No experimentation evidence"],
              "recommendation": "Apply after adding experiment context."
            }
            """
        if "evidence_confidence_score" in prompt:
            return """
            {
              "supported_strengths": ["SQL dashboard evidence"],
              "unsupported_strengths": [],
              "supported_gaps": ["No experimentation evidence"],
              "unsupported_gaps": [],
              "audit_notes": ["Dashboard evidence is present; experimentation remains a gap."],
              "evidence_confidence_score": 82
            }
            """
        if "next_steps" in prompt and "cv_summary_rewrite" in prompt:
            return """
            {
              "next_steps": ["Add experiment context to the dashboard project."],
              "cv_summary_rewrite": "SQL dashboard builder with stakeholder reporting experience.",
              "outreach_message": "Hi, I built SQL dashboards and can discuss stakeholder reporting impact.",
              "interview_questions": ["How did you measure dashboard success?"]
            }
            """
        raise AssertionError("Unexpected prompt")

    graph = build_graph(retrieve_fn=fake_retrieve, chat_fn=fake_chat)
    result = graph.invoke({"user_query": "Which internship fits me best?", "selected_role": "Data analyst intern"})

    assert result["next_steps"] == ["Add experiment context to the dashboard project."]
    assert result["cv_summary_rewrite"] == "SQL dashboard builder with stakeholder reporting experience."
    assert result["evidence_confidence_score"] == 82


def test_build_graph_runs_candidate_then_job_retrieval_paths():
    calls = []

    def fake_retrieve(query: str, k: int):
        calls.append(query)
        if "candidate evidence" in query:
            return [
                Document(
                    "Candidate built LangGraph RAG apps.",
                    metadata={"filename": "projects.md", "source_type": "project"},
                ),
                Document(
                    "AI Engineer requirements",
                    metadata={"filename": "ai.md", "source_type": "job"},
                ),
            ]
        return [
            Document(
                "Candidate built LangGraph RAG apps.",
                metadata={"filename": "projects.md", "source_type": "project"},
            ),
            Document(
                "AI Engineer requirements",
                metadata={"filename": "ai.md", "source_type": "job"},
            ),
        ]

    graph = build_graph(retrieve_fn=fake_retrieve)
    result = graph.invoke({"user_query": "Which role fits me?", "selected_role": "AI Engineer Intern"})

    assert len(calls) == 2
    assert "candidate evidence" in calls[0]
    assert "job requirements" in calls[1]
    assert result["candidate_evidence_snippets"] == ["Candidate built LangGraph RAG apps."]
    assert result["job_requirement_snippets"] == ["AI Engineer requirements"]
    assert [chunk["metadata"]["source_type"] for chunk in result["retrieved_chunks"]] == ["project", "job"]
    assert result["completed_agents"] == [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "rank_roles",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ]
    worker_trace = [entry["agent"] for entry in result["agent_trace"] if entry["agent"] != "supervisor"]
    assert worker_trace == result["completed_agents"]
    assert any(entry["agent"] == "supervisor" for entry in result["agent_trace"])


def test_build_graph_adds_role_rankings_before_final_answer():
    def fake_retrieve(query: str, k: int):
        return [
            Document(
                "Candidate built LangGraph RAG apps.",
                metadata={"filename": "projects.md", "source_type": "project"},
            ),
            Document(
                "Build RAG systems with LangGraph.",
                metadata={
                    "filename": "ai.md",
                    "source_type": "job",
                    "role_name": "AI Engineer Intern",
                },
            ),
            Document(
                "Analyze campaigns with SQL.",
                metadata={
                    "filename": "marketing.md",
                    "source_type": "job",
                    "role_name": "Marketing Analytics Intern",
                },
            ),
        ]

    def fake_supervisor_chat(prompt: str):
        return '{"user_intent": "role_ranking", "reason": "The user asked to rank internships."}'

    graph = build_graph(retrieve_fn=fake_retrieve, supervisor_chat_fn=fake_supervisor_chat)
    result = graph.invoke({"user_query": "Rank internships for me."})

    assert result["user_intent"] == "role_ranking"
    assert result["completed_agents"] == [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "rank_roles",
        "format_response",
    ]
    assert len(result["role_rankings"]) == 2
    assert all("role_name" in ranking for ranking in result["role_rankings"])
    assert result["role_rankings"][0]["fit_score"] >= result["role_rankings"][1]["fit_score"]


def test_build_graph_uses_interview_prep_route_for_interview_question():
    def fake_retrieve(query: str, k: int):
        return [
            Document(
                "Candidate built SQL dashboards.",
                metadata={"filename": "projects.md", "source_type": "project"},
            ),
            Document(
                "Role requires dashboard communication.",
                metadata={"filename": "analytics.md", "source_type": "job", "role_name": "Data Analyst Intern"},
            ),
        ]

    def fake_supervisor_chat(prompt: str):
        return '{"user_intent": "interview_prep", "reason": "The user asked for interview preparation."}'

    graph = build_graph(retrieve_fn=fake_retrieve, supervisor_chat_fn=fake_supervisor_chat)
    result = graph.invoke({"user_query": "What interview questions should I prepare?"})

    assert result["user_intent"] == "interview_prep"
    assert result["completed_agents"] == [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ]
    assert "Interview prep" in result["final_answer"]
    assert "Fit score:" not in result["final_answer"]


def test_build_graph_audits_evidence_before_final_answer():
    def fake_retrieve(query: str, k: int):
        return [
            Document(
                "Candidate built LangGraph RAG apps.",
                metadata={"filename": "projects.md", "source_type": "project"},
            ),
            Document(
                "Build RAG systems with LangGraph.",
                metadata={"filename": "ai.md", "source_type": "job", "role_name": "AI Engineer Intern"},
            ),
        ]

    def fake_chat(prompt: str):
        if "evidence_confidence_score" in prompt:
            return """
            {
              "supported_strengths": ["RAG evidence"],
              "unsupported_strengths": [],
              "supported_gaps": [],
              "unsupported_gaps": [],
              "audit_notes": ["RAG claim is grounded in both candidate and job evidence."],
              "evidence_confidence_score": 91
            }
            """
        if "Return only valid JSON with this shape" in prompt and "fit_score" in prompt:
            return """
            {
              "fit_score": 90,
              "strengths": ["RAG evidence"],
              "gaps": [],
              "recommendation": "Prioritize this role."
            }
            """
        if "next_steps" in prompt and "cv_summary_rewrite" in prompt:
            return """
            {
              "next_steps": ["Tailor the CV summary around the RAG project."],
              "cv_summary_rewrite": "AI engineering candidate with LangGraph RAG project evidence.",
              "outreach_message": "Hi, I built a LangGraph RAG app and would love to discuss this internship.",
              "interview_questions": ["How did you evaluate retrieval quality?"]
            }
            """
        raise AssertionError("Unexpected prompt")

    graph = build_graph(retrieve_fn=fake_retrieve, chat_fn=fake_chat)
    result = graph.invoke({"user_query": "Which role fits me?", "selected_role": "AI Engineer Intern"})

    assert result["evidence_confidence_score"] == 91
    assert "Evidence confidence: 91/100" not in result["final_answer"]
    assert "RAG claim is grounded" not in result["final_answer"]


def test_build_graph_revises_and_reaudits_unsupported_claims():
    audit_calls = []

    def fake_retrieve(query: str, k: int):
        return [
            Document(
                "Candidate built LangGraph RAG apps.",
                metadata={"filename": "projects.md", "source_type": "project"},
            ),
            Document(
                "Build RAG systems with LangGraph.",
                metadata={"filename": "ai.md", "source_type": "job", "role_name": "AI Engineer Intern"},
            ),
        ]

    def fake_chat(prompt: str):
        if "Evidence Auditor Agent" in prompt:
            audit_calls.append(prompt)
            if len(audit_calls) == 1:
                return """
                {
                  "supported_strengths": ["RAG evidence"],
                  "unsupported_strengths": ["Executive leadership"],
                  "supported_gaps": [],
                  "unsupported_gaps": [],
                  "audit_notes": ["Leadership is not supported by retrieved evidence."],
                  "evidence_confidence_score": 55
                }
                """
            return """
            {
              "supported_strengths": ["RAG evidence"],
              "unsupported_strengths": [],
              "supported_gaps": [],
              "unsupported_gaps": [],
              "audit_notes": ["Revised claims are grounded."],
              "evidence_confidence_score": 95
            }
            """
        if "Revision Agent" in prompt:
            return """
            {
              "fit_score": 82,
              "strengths": ["RAG evidence"],
              "gaps": [],
              "recommendation": "Apply with the LangGraph RAG project as the main evidence."
            }
            """
        if "Return only valid JSON with this shape" in prompt and "fit_score" in prompt:
            return """
            {
              "fit_score": 90,
              "strengths": ["RAG evidence", "Executive leadership"],
              "gaps": [],
              "recommendation": "Apply strongly because of leadership."
            }
            """
        if "next_steps" in prompt and "cv_summary_rewrite" in prompt:
            return """
            {
              "next_steps": ["Lead with the RAG project evidence."],
              "cv_summary_rewrite": "AI engineering candidate with LangGraph RAG project evidence.",
              "outreach_message": "Hi, I built a LangGraph RAG app and would love to discuss this internship.",
              "interview_questions": ["How did you evaluate retrieval quality?"]
            }
            """
        raise AssertionError("Unexpected prompt")

    graph = build_graph(retrieve_fn=fake_retrieve, chat_fn=fake_chat)
    result = graph.invoke({"user_query": "Which role fits me?", "selected_role": "AI Engineer Intern"})

    assert len(audit_calls) == 2
    assert result["revision_count"] == 1
    assert result["strengths"] == ["RAG evidence"]
    assert result["unsupported_strengths"] == []
    assert result["evidence_confidence_score"] == 95
    assert "revise_match" in result["completed_agents"]


def test_build_graph_can_use_hybrid_supervisor_router():
    supervisor_prompts = []

    def fake_retrieve(query: str, k: int):
        return [
            Document(
                "Candidate built SQL dashboards.",
                metadata={"filename": "projects.md", "source_type": "project"},
            ),
            Document(
                "Analyze dashboards with SQL.",
                metadata={"filename": "analytics.md", "source_type": "job", "role_name": "Data Analyst Intern"},
            ),
        ]

    def fake_supervisor_chat(prompt: str):
        supervisor_prompts.append(prompt)
        assert "Supervisor Intent Router Agent" in prompt
        return '{"user_intent": "match_report", "reason": "The user wants a match explanation."}'

    graph = build_graph(retrieve_fn=fake_retrieve, supervisor_chat_fn=fake_supervisor_chat)
    result = graph.invoke({"user_query": "Which role fits me?", "selected_role": "Data Analyst Intern"})

    assert result["next_agent"] == "END"
    assert result["supervisor_mode"] == "deterministic"
    assert supervisor_prompts
    assert any(entry["agent"] == "supervisor" and entry["mode"] == "llm" for entry in result["agent_trace"])
    assert "final_answer" in result
