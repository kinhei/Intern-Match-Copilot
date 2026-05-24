from pydantic import ValidationError

from app.graph.state import GraphState
from app.models.schemas import ActionResult, EvidenceAuditResult, MatchResult


def test_match_result_requires_fit_score_between_zero_and_one_hundred():
    result = MatchResult(
        fit_score=82,
        strengths=["SQL project evidence"],
        gaps=["No cloud deployment evidence"],
        recommendation="Apply after tailoring the project summary.",
    )

    assert result.fit_score == 82


def test_match_result_rejects_invalid_fit_score():
    try:
        MatchResult(
            fit_score=120,
            strengths=[],
            gaps=[],
            recommendation="",
        )
    except ValidationError as error:
        assert "less than or equal to 100" in str(error)
    else:
        raise AssertionError("Expected ValidationError for invalid fit score")


def test_action_result_has_default_optional_lists():
    result = ActionResult(next_steps=["Tailor CV summary"])

    assert result.cv_summary_rewrite == ""
    assert result.outreach_message == ""
    assert result.interview_questions == []


def test_evidence_audit_result_has_defaults_and_confidence_bounds():
    result = EvidenceAuditResult(evidence_confidence_score=86)

    assert result.supported_strengths == []
    assert result.unsupported_strengths == []
    assert result.supported_gaps == []
    assert result.unsupported_gaps == []
    assert result.audit_notes == []
    assert result.evidence_confidence_score == 86


def test_evidence_audit_result_rejects_invalid_confidence_score():
    try:
        EvidenceAuditResult(evidence_confidence_score=101)
    except ValidationError as error:
        assert "less than or equal to 100" in str(error)
    else:
        raise AssertionError("Expected ValidationError for invalid confidence score")


def test_graph_state_declares_evidence_audit_fields():
    expected_fields = {
        "supported_strengths",
        "unsupported_strengths",
        "supported_gaps",
        "unsupported_gaps",
        "audit_notes",
        "evidence_confidence_score",
        "next_agent",
        "user_intent",
        "agent_plan",
        "completed_agents",
        "agent_trace",
        "supervisor_mode",
        "supervisor_notes",
        "revision_count",
        "revision_notes",
    }

    assert expected_fields.issubset(GraphState.__annotations__)


def test_graph_state_accepts_minimal_query_state():
    state: GraphState = {"user_query": "Which internship fits me best?"}

    assert state["user_query"].startswith("Which internship")
