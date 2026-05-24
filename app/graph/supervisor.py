from collections.abc import Callable
from collections import Counter
import json

from app.graph.state import GraphState

ChatFn = Callable[[str], str]

SUPERVISED_AGENT_ORDER = [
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

INTENT_AGENT_PLANS = {
    "match_report": SUPERVISED_AGENT_ORDER,
    "role_ranking": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "rank_roles",
        "format_response",
    ],
    "gap_analysis": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ],
    "action_plan": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ],
    "cv_rewrite": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ],
    "outreach_message": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ],
    "interview_prep": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "generate_actions",
        "format_response",
    ],
    "evidence_question": [
        "retrieve_candidate_evidence",
        "retrieve_job_requirements",
        "analyze_match",
        "audit_evidence",
        "revise_match",
        "audit_evidence",
        "format_response",
    ],
}

DEFAULT_INTENT = "match_report"


def make_supervisor_node(chat_fn: ChatFn | None = None) -> Callable[[GraphState], GraphState]:
    """Create a supervisor that lets the LLM choose intent, then safely routes a validated plan."""

    def supervise(state: GraphState) -> GraphState:
        user_intent, mode, notes = _resolve_intent(state, chat_fn)
        agent_plan = state.get("agent_plan") or INTENT_AGENT_PLANS[user_intent]
        next_agent = _deterministic_next_agent(state, agent_plan)
        return _supervisor_updates(state, next_agent, mode, notes, user_intent, agent_plan)

    return supervise


def route_next_agent(state: GraphState) -> str:
    """Return the next graph edge selected by the supervisor."""
    next_agent = state.get("next_agent", "END")
    if next_agent == "END":
        return "__end__"
    return next_agent


def _resolve_intent(state: GraphState, chat_fn: ChatFn | None) -> tuple[str, str, list[str]]:
    if state.get("user_intent"):
        return state["user_intent"], "deterministic", []

    if chat_fn is None:
        return DEFAULT_INTENT, "deterministic", []

    try:
        user_intent, reason = _classify_intent_with_llm(state, chat_fn)
    except Exception as error:
        return DEFAULT_INTENT, "deterministic", [f"LLM intent routing failed; default route used: {error}"]

    if user_intent not in INTENT_AGENT_PLANS:
        return DEFAULT_INTENT, "deterministic", [f"LLM intent {user_intent!r} ignored because it was not allowed."]

    return user_intent, "llm", [reason]


def _classify_intent_with_llm(state: GraphState, chat_fn: ChatFn) -> tuple[str, str]:
    prompt = f"""
Supervisor Intent Router Agent

Classify the user's question into exactly one allowed intent. The chosen intent determines which specialist agents will run and which response format the user receives.

User question:
{state.get("user_query", "")}

Selected role:
{state.get("selected_role", "")}

Allowed intents:
{_format_items(list(INTENT_AGENT_PLANS))}

Intent guide:
- match_report: compare candidate fit against a role or explain which internship fits best and why
- role_ranking: rank multiple internship roles
- gap_analysis: focus on missing or weak areas
- action_plan: focus on concrete next steps
- cv_rewrite: rewrite or improve CV/resume/profile summary text
- outreach_message: draft recruiter outreach, email, or message
- interview_prep: generate interview prep questions or talking points
- evidence_question: explain sources, citations, support, or why a claim was made

Return only valid JSON matching this shape:
{{
  "user_intent": "one allowed intent",
  "reason": "brief reason for the classification"
}}
"""
    parsed = _parse_json_object(chat_fn(prompt))
    return str(parsed.get("user_intent", "")), str(parsed.get("reason", ""))


def _deterministic_next_agent(state: GraphState, agent_plan: list[str]) -> str:
    completed_counts = Counter(state.get("completed_agents", []))
    revision_needed = _revision_needed(state)
    revision_done = state.get("revision_count", 0) > 0 or completed_counts["revise_match"] > 0
    skip_revision_loop = _has_audit_result(state) and not revision_needed and not revision_done

    for agent_name in agent_plan:
        if agent_name == "revise_match" and skip_revision_loop:
            continue
        if agent_name == "audit_evidence" and skip_revision_loop and completed_counts["audit_evidence"] == 0:
            continue
        if agent_name == "revise_match" and not revision_needed and not revision_done:
            continue
        if completed_counts[agent_name] > 0:
            completed_counts[agent_name] -= 1
            continue
        if agent_name == "audit_evidence" and revision_done and completed_counts["audit_evidence"] == 0:
            return agent_name
        if agent_name != "revise_match" or revision_needed:
            return agent_name
    return "END"


def _revision_needed(state: GraphState) -> bool:
    if not _has_audit_result(state) or state.get("revision_count", 0) >= 1:
        return False
    unsupported_claims = [*state.get("unsupported_strengths", []), *state.get("unsupported_gaps", [])]
    return bool(unsupported_claims) or state.get("evidence_confidence_score", 100) < 70


def _has_audit_result(state: GraphState) -> bool:
    return (
        "evidence_confidence_score" in state
        or "unsupported_strengths" in state
        or "unsupported_gaps" in state
    )


def _supervisor_updates(
    state: GraphState,
    next_agent: str,
    supervisor_mode: str,
    notes: list[str],
    user_intent: str,
    agent_plan: list[str],
) -> GraphState:
    trace_entry = {
        "agent": "supervisor",
        "next_agent": next_agent,
        "mode": supervisor_mode,
        "user_intent": user_intent,
    }
    return {
        "next_agent": next_agent,
        "user_intent": user_intent,
        "agent_plan": agent_plan,
        "supervisor_mode": supervisor_mode,
        "supervisor_notes": [*state.get("supervisor_notes", []), *notes],
        "agent_trace": [*state.get("agent_trace", []), trace_entry],
    }


def _parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(cleaned[start : end + 1])


def _format_items(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)
