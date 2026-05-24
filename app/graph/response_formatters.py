import re

from app.graph.state import GraphState


def format_response(state: GraphState) -> GraphState:
    """Render the graph state as a readable answer for the UI."""
    user_intent = state.get("user_intent", "match_report")
    if user_intent == "role_ranking":
        lines = _format_role_ranking_response(state)
    elif user_intent == "interview_prep":
        lines = _format_interview_prep_response(state)
    elif user_intent == "cv_rewrite":
        lines = _format_cv_rewrite_response(state)
    elif user_intent == "outreach_message":
        lines = _format_outreach_response(state)
    elif user_intent == "gap_analysis":
        lines = _format_gap_analysis_response(state)
    elif user_intent == "action_plan":
        lines = _format_action_plan_response(state)
    elif user_intent == "evidence_question":
        lines = _format_evidence_question_response(state)
    else:
        lines = _format_match_report_response(state)
    return {"final_answer": "\n".join(lines).strip()}


def format_retrieved_chunks(chunks: list[dict], max_snippet_chars: int = 240) -> list[str]:
    """Format retrieved chunks with source metadata for user-facing citations."""
    if not chunks:
        return ["- None found."]
    return [_format_retrieved_chunk(chunk, max_snippet_chars=max_snippet_chars) for chunk in chunks]


def _format_match_report_response(state: GraphState) -> list[str]:
    return [
        f"Fit score: {state.get('fit_score', 0)}/100",
        "",
        "Strengths:",
        *_format_bullets(state.get("strengths", [])),
        "",
        "Gaps:",
        *_format_bullets(state.get("gaps", [])),
        "",
        f"Recommendation: {state.get('recommendation', '')}",
        "",
        "Next steps:",
        *_format_bullets(state.get("next_steps", [])),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_role_ranking_response(state: GraphState) -> list[str]:
    rankings = state.get("role_rankings", [])
    if rankings:
        ranking_lines = [
            f"- {index}. {ranking.get('role_name', 'Unknown role')} ({ranking.get('fit_score', 0)}/100): "
            f"{ranking.get('recommendation', '')}"
            for index, ranking in enumerate(rankings, start=1)
        ]
    else:
        ranking_lines = ["- No roles could be ranked from the retrieved job evidence."]
    return [
        "Internship ranking:",
        *ranking_lines,
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_interview_prep_response(state: GraphState) -> list[str]:
    return [
        "Interview prep:",
        *_format_bullets(state.get("interview_questions", [])),
        "",
        "Focus areas:",
        *_format_bullets(_combine_items(state.get("strengths", []), state.get("gaps", []))),
        "",
        "Practice next steps:",
        *_format_bullets(state.get("next_steps", [])),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_cv_rewrite_response(state: GraphState) -> list[str]:
    return [
        "CV summary rewrite:",
        state.get("cv_summary_rewrite", "") or "No CV rewrite could be generated from the available evidence.",
        "",
        "Supporting points:",
        *_format_bullets(state.get("strengths", [])),
        "",
        "Next steps:",
        *_format_bullets(state.get("next_steps", [])),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_outreach_response(state: GraphState) -> list[str]:
    return [
        "Outreach message:",
        state.get("outreach_message", "") or "No outreach message could be generated from the available evidence.",
        "",
        "Why this message fits:",
        *_format_bullets(state.get("strengths", [])),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_gap_analysis_response(state: GraphState) -> list[str]:
    return [
        "Gap analysis:",
        *_format_bullets(state.get("gaps", [])),
        "",
        "How to close the gaps:",
        *_format_bullets(state.get("next_steps", [])),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_action_plan_response(state: GraphState) -> list[str]:
    return [
        "Action plan:",
        *_format_bullets(state.get("next_steps", [])),
        "",
        "Recommendation:",
        state.get("recommendation", ""),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_evidence_question_response(state: GraphState) -> list[str]:
    return [
        "Evidence answer:",
        "These are the retrieved sources supporting the current analysis.",
        "",
        "Supported claims:",
        *_format_bullets(_combine_items(state.get("supported_strengths", []), state.get("supported_gaps", []))),
        "",
        "Needs caution:",
        *_format_bullets(_combine_items(state.get("unsupported_strengths", []), state.get("unsupported_gaps", []))),
        "",
        "Evidence:",
        *format_retrieved_chunks(state.get("retrieved_chunks", [])),
    ]


def _format_retrieved_chunk(chunk: dict, max_snippet_chars: int) -> str:
    metadata = chunk.get("metadata", {})
    filename = metadata.get("filename") or "unknown source"
    source_type = metadata.get("source_type") or "unknown type"
    role_name = metadata.get("role_name") or ""
    chunk_index = metadata.get("chunk_index", "unknown")
    snippet = _clean_citation_snippet(chunk.get("page_content", ""), max_snippet_chars=max_snippet_chars)

    parts = [filename, source_type]
    if role_name:
        parts.append(role_name)
    parts.append(f"chunk {chunk_index}")
    return f"- {' | '.join(parts)}: {snippet}"


def _clean_citation_snippet(text: str, max_snippet_chars: int) -> str:
    cleaned = re.sub(r"(^|\s)[#*_`>\-•]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_snippet_chars:
        return cleaned
    return cleaned[:max_snippet_chars].rstrip(" .,;:") + "..."


def _format_bullets(items: list[str]) -> list[str]:
    if not items:
        return ["- None found."]
    return [f"- {item}" for item in items]


def _combine_items(first: list[str], second: list[str]) -> list[str]:
    return [*first, *second]
