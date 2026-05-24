from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    user_query: str
    selected_role: str
    retrieved_chunks: list[dict[str, Any]]
    evidence_snippets: list[str]
    candidate_chunks: list[dict[str, Any]]
    job_chunks: list[dict[str, Any]]
    candidate_evidence_snippets: list[str]
    job_requirement_snippets: list[str]
    analysis_mode: str
    analysis_error: str
    fit_score: int
    strengths: list[str]
    gaps: list[str]
    recommendation: str
    supported_strengths: list[str]
    unsupported_strengths: list[str]
    supported_gaps: list[str]
    unsupported_gaps: list[str]
    audit_notes: list[str]
    evidence_confidence_score: int
    next_agent: str
    user_intent: str
    agent_plan: list[str]
    completed_agents: list[str]
    agent_trace: list[dict[str, Any]]
    supervisor_mode: str
    supervisor_notes: list[str]
    revision_count: int
    revision_notes: list[str]
    next_steps: list[str]
    cv_summary_rewrite: str
    outreach_message: str
    interview_questions: list[str]
    role_rankings: list[dict[str, Any]]
    final_answer: str
