from app.graph.supervisor import make_supervisor_node, route_next_agent


def test_supervisor_uses_llm_to_choose_user_intent_and_plan():
    def fake_chat(prompt: str):
        assert "Supervisor Intent Router Agent" in prompt
        assert "Allowed intents" in prompt
        return """
        {
          "user_intent": "interview_prep",
          "reason": "The user wants to prepare for interview conversations."
        }
        """

    node = make_supervisor_node(fake_chat)
    updates = node({"user_query": "Help me get ready to talk with recruiters."})

    assert updates["user_intent"] == "interview_prep"
    assert updates["agent_plan"] == [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ]
    assert updates["next_agent"] == "retrieve_candidate_evidence"
    assert updates["supervisor_mode"] == "llm"
    assert "prepare for interview" in updates["supervisor_notes"][-1]


def test_supervisor_falls_back_to_match_report_without_llm():
    node = make_supervisor_node()
    updates = node({"user_query": "Help me get ready to talk with recruiters."})

    assert updates["user_intent"] == "match_report"
    assert updates["next_agent"] == "retrieve_candidate_evidence"
    assert updates["supervisor_mode"] == "deterministic"


def test_supervisor_falls_back_for_invalid_llm_intent():
    def fake_chat(prompt: str):
        return '{"user_intent": "make_up_a_route", "reason": "invalid"}'

    node = make_supervisor_node(fake_chat)
    updates = node({"user_query": "Help me get ready to talk with recruiters."})

    assert updates["user_intent"] == "match_report"
    assert updates["next_agent"] == "retrieve_candidate_evidence"
    assert updates["supervisor_mode"] == "deterministic"
    assert "ignored" in updates["supervisor_notes"][-1]


def test_supervisor_routes_through_existing_intent_plan_without_reclassifying():
    def fake_chat(prompt: str):
        raise AssertionError("Intent should already be set")

    node = make_supervisor_node(fake_chat)
    updates = node(
        {
            "user_intent": "cv_rewrite",
            "agent_plan": [
                "retrieve_candidate_evidence",
                "retrieve_job_requirements",
                "analyze_match",
                "audit_evidence",
                "generate_actions",
                "format_response",
            ],
            "completed_agents": [
                "retrieve_candidate_evidence",
                "retrieve_job_requirements",
                "analyze_match",
            ],
        }
    )

    assert updates["user_intent"] == "cv_rewrite"
    assert updates["next_agent"] == "audit_evidence"
    assert updates["supervisor_mode"] == "deterministic"


def test_supervisor_routes_to_reviser_when_audit_finds_unsupported_claims():
    node = make_supervisor_node()
    updates = node(
        {
            "user_intent": "match_report",
            "completed_agents": [
                "retrieve_candidate_evidence",
                "retrieve_job_requirements",
                "rank_roles",
                "analyze_match",
                "audit_evidence",
            ],
            "unsupported_strengths": ["Executive leadership"],
            "unsupported_gaps": [],
            "revision_count": 0,
        }
    )

    assert updates["next_agent"] == "revise_match"


def test_supervisor_routes_back_to_auditor_after_revision():
    node = make_supervisor_node()
    updates = node(
        {
            "user_intent": "match_report",
            "completed_agents": [
                "retrieve_candidate_evidence",
                "retrieve_job_requirements",
                "rank_roles",
                "analyze_match",
                "audit_evidence",
                "revise_match",
            ],
            "revision_count": 1,
        }
    )

    assert updates["next_agent"] == "audit_evidence"


def test_supervisor_skips_revision_when_audit_is_confident():
    node = make_supervisor_node()
    updates = node(
        {
            "user_intent": "match_report",
            "completed_agents": [
                "retrieve_candidate_evidence",
                "retrieve_job_requirements",
                "rank_roles",
                "analyze_match",
                "audit_evidence",
            ],
            "unsupported_strengths": [],
            "unsupported_gaps": [],
            "evidence_confidence_score": 95,
            "revision_count": 0,
        }
    )

    assert updates["next_agent"] == "generate_actions"


def test_route_next_agent_returns_end_after_workflow_is_complete():
    assert route_next_agent({"next_agent": "END"}) == "__end__"
