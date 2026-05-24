from collections.abc import Callable
import json
import re

from langchain_core.documents import Document

from app.graph.state import GraphState
from app.models.schemas import ActionResult, EvidenceAuditResult, MatchResult, RoleRanking

RetrieveFn = Callable[[str, int], list[Document]]
ChatFn = Callable[[str], str]


def make_retrieve_evidence_node(retrieve_fn: RetrieveFn, k: int = 6) -> Callable[[GraphState], GraphState]:
    """Create a retrieval node bound to a retriever function."""

    def retrieve_evidence(state: GraphState) -> GraphState:
        query = _build_retrieval_query(state)
        documents = retrieve_fn(query, k)
        return {
            "retrieved_chunks": [_serialize_document(document) for document in documents],
            "evidence_snippets": [document.page_content for document in documents],
        }

    return retrieve_evidence


def make_retrieve_candidate_evidence_node(retrieve_fn: RetrieveFn, k: int = 12) -> Callable[[GraphState], GraphState]:
    """Create a retrieval node that keeps only candidate-side evidence."""

    def retrieve_candidate_evidence(state: GraphState) -> GraphState:
        query = _build_candidate_retrieval_query(state)
        documents = _filter_documents_by_source_type(retrieve_fn(query, k), {"cv", "project"})
        chunks = [_serialize_document(document) for document in documents]
        return {
            "candidate_chunks": chunks,
            "candidate_evidence_snippets": [document.page_content for document in documents],
            "retrieved_chunks": _combine_retrieved_chunks(chunks, state.get("job_chunks", [])),
            "evidence_snippets": _combine_snippets(
                [document.page_content for document in documents],
                state.get("job_requirement_snippets", []),
            ),
        }

    return retrieve_candidate_evidence


def make_retrieve_job_requirements_node(retrieve_fn: RetrieveFn, k: int = 12) -> Callable[[GraphState], GraphState]:
    """Create a retrieval node that keeps only job-side requirements."""

    def retrieve_job_requirements(state: GraphState) -> GraphState:
        query = _build_job_retrieval_query(state)
        documents = _filter_documents_by_source_type(retrieve_fn(query, k), {"job"})
        chunks = [_serialize_document(document) for document in documents]
        return {
            "job_chunks": chunks,
            "job_requirement_snippets": [document.page_content for document in documents],
            "retrieved_chunks": _combine_retrieved_chunks(state.get("candidate_chunks", []), chunks),
            "evidence_snippets": _combine_snippets(
                state.get("candidate_evidence_snippets", []),
                [document.page_content for document in documents],
            ),
        }

    return retrieve_job_requirements


def make_analyze_match_node(chat_fn: ChatFn | None = None) -> Callable[[GraphState], GraphState]:
    """Create an analysis node that uses an LLM when configured."""

    def analyze(state: GraphState) -> GraphState:
        if chat_fn is None:
            return {
                **analyze_match(state),
                "analysis_mode": "fallback",
                "analysis_error": "",
            }
        try:
            result = _analyze_match_with_llm(state, chat_fn)
        except Exception as error:
            return {
                **analyze_match(state),
                "analysis_mode": "fallback",
                "analysis_error": str(error),
            }
        return {
            **result,
            "analysis_mode": "llm",
            "analysis_error": "",
        }

    return analyze


def analyze_match(state: GraphState) -> GraphState:
    """Create a first-pass match analysis from retrieved evidence."""
    snippets = state.get("evidence_snippets", [])
    if not snippets:
        return {
            "fit_score": 0,
            "strengths": [],
            "gaps": ["No supporting evidence was retrieved."],
            "recommendation": "Build or refresh the document index, then ask again.",
        }

    combined = " ".join(snippets).lower()
    strengths = _detect_strengths(combined)
    gaps = _detect_gaps(combined)
    fit_score = min(95, 45 + len(strengths) * 12 - len(gaps) * 4)

    return {
        "fit_score": max(0, fit_score),
        "strengths": strengths or ["Relevant supporting evidence was retrieved."],
        "gaps": gaps,
        "recommendation": "Prioritize this role if the strengths match the internship requirements.",
    }


def generate_actions(state: GraphState) -> GraphState:
    """Generate simple next steps from the analysis result."""
    gaps = state.get("gaps", [])
    next_steps = [f"Add evidence for {gap}." for gap in gaps if not gap.startswith("No supporting evidence")]
    if not next_steps:
        next_steps = ["Tailor the CV summary around the strongest retrieved evidence."]

    return {
        "next_steps": next_steps,
        "recommendation": state.get("recommendation", ""),
        "cv_summary_rewrite": "Highlight the most relevant project evidence for this internship.",
        "outreach_message": "Hi, I am interested in this internship and have relevant project experience I would love to discuss.",
        "interview_questions": [
            "Which project best demonstrates the skills this role needs?",
            "What trade-offs did you make in that project?",
            "How would you apply that experience in this internship?",
        ],
    }


def make_generate_actions_node(chat_fn: ChatFn | None = None) -> Callable[[GraphState], GraphState]:
    """Create an action-generation node that uses an LLM when configured."""

    def generate(state: GraphState) -> GraphState:
        if chat_fn is None:
            return generate_actions(state)
        try:
            return _generate_actions_with_llm(state, chat_fn)
        except Exception:
            return generate_actions(state)

    return generate


def make_audit_evidence_node(chat_fn: ChatFn | None = None) -> Callable[[GraphState], GraphState]:
    """Create an evidence-auditing node that checks analysis claims."""

    def audit(state: GraphState) -> GraphState:
        if chat_fn is None:
            return audit_evidence(state)
        try:
            return _audit_evidence_with_llm(state, chat_fn)
        except Exception as error:
            fallback = audit_evidence(state)
            return {
                **fallback,
                "audit_notes": [
                    f"Fallback audit used because LLM audit failed: {error}",
                    *fallback.get("audit_notes", []),
                ],
            }

    return audit


def make_revise_match_node(chat_fn: ChatFn | None = None) -> Callable[[GraphState], GraphState]:
    """Create a node that revises unsupported match claims after an evidence audit."""

    def revise(state: GraphState) -> GraphState:
        if chat_fn is None:
            return revise_match(state)
        try:
            result = _revise_match_with_llm(state, chat_fn)
        except Exception as error:
            fallback = revise_match(state)
            return {
                **fallback,
                "revision_notes": [
                    *fallback.get("revision_notes", []),
                    f"Fallback revision used because LLM revision failed: {error}",
                ],
            }
        return {
            **result,
            "revision_count": state.get("revision_count", 0) + 1,
            "revision_notes": [
                *state.get("revision_notes", []),
                "LLM revision removed or softened unsupported audited claims.",
            ],
        }

    return revise


def revise_match(state: GraphState) -> GraphState:
    """Revise match analysis by keeping only audit-supported claims."""
    unsupported_strengths = set(state.get("unsupported_strengths", []))
    unsupported_gaps = set(state.get("unsupported_gaps", []))

    strengths = state.get("supported_strengths", []) or [
        strength for strength in state.get("strengths", []) if strength not in unsupported_strengths
    ]
    gaps = state.get("supported_gaps", []) or [
        gap for gap in state.get("gaps", []) if gap not in unsupported_gaps
    ]

    return {
        "fit_score": min(state.get("fit_score", 0), _revised_fit_score(state, strengths, gaps)),
        "strengths": strengths,
        "gaps": gaps,
        "recommendation": _revised_recommendation(strengths, gaps),
        "revision_count": state.get("revision_count", 0) + 1,
        "revision_notes": [
            *state.get("revision_notes", []),
            "Removed unsupported claims identified by the evidence audit.",
        ],
    }


def audit_evidence(state: GraphState) -> GraphState:
    """Create a deterministic audit when LLM auditing is unavailable."""
    strengths = state.get("strengths", [])
    gaps = state.get("gaps", [])
    evidence_text = _build_audit_evidence_text(state)

    if not evidence_text.strip():
        return {
            "supported_strengths": [],
            "unsupported_strengths": strengths,
            "supported_gaps": [],
            "unsupported_gaps": gaps,
            "audit_notes": ["No retrieved evidence was available for auditing."],
            "evidence_confidence_score": 0,
        }

    supported_strengths, unsupported_strengths = _partition_supported_claims(strengths, evidence_text)
    supported_gaps, unsupported_gaps = _partition_supported_claims(gaps, evidence_text)
    total_claims = len(strengths) + len(gaps)
    supported_claims = len(supported_strengths) + len(supported_gaps)
    confidence = round((supported_claims / total_claims) * 100) if total_claims else 100

    return {
        "supported_strengths": supported_strengths,
        "unsupported_strengths": unsupported_strengths,
        "supported_gaps": supported_gaps,
        "unsupported_gaps": unsupported_gaps,
        "audit_notes": ["Rule-based audit compared analysis claims against retrieved evidence text."],
        "evidence_confidence_score": confidence,
    }


def make_rank_roles_node(chat_fn: ChatFn | None = None) -> Callable[[GraphState], GraphState]:
    """Create a node that ranks each retrieved job role against candidate evidence."""

    def rank_roles(state: GraphState) -> GraphState:
        candidate_snippets = state.get("candidate_evidence_snippets", [])
        role_groups = _group_job_chunks_by_role(state.get("job_chunks", []))
        rankings = []

        for role_key, role_chunks in role_groups.items():
            role_name = _display_role_name(role_key, role_chunks)
            job_snippets = [chunk.get("page_content", "") for chunk in role_chunks]
            analysis_state: GraphState = {
                "selected_role": role_name,
                "candidate_evidence_snippets": candidate_snippets,
                "job_requirement_snippets": job_snippets,
                "evidence_snippets": _combine_snippets(candidate_snippets, job_snippets),
            }
            if chat_fn is None:
                result = analyze_match(analysis_state)
            else:
                try:
                    result = _analyze_match_with_llm(analysis_state, chat_fn)
                except Exception:
                    result = analyze_match(analysis_state)
            rankings.append(
                RoleRanking(
                    role_name=role_name,
                    fit_score=result.get("fit_score", 0),
                    top_strengths=result.get("strengths", [])[:3],
                    top_gaps=result.get("gaps", [])[:3],
                    recommendation=result.get("recommendation", ""),
                ).model_dump()
            )

        return {"role_rankings": sorted(rankings, key=lambda ranking: ranking["fit_score"], reverse=True)}

    return rank_roles


def _build_retrieval_query(state: GraphState) -> str:
    selected_role = state.get("selected_role", "")
    user_query = state.get("user_query", "")
    return f"{selected_role}\n{user_query}".strip()


def _build_candidate_retrieval_query(state: GraphState) -> str:
    base_query = _build_retrieval_query(state)
    return f"candidate evidence cv project\n{base_query}".strip()


def _build_job_retrieval_query(state: GraphState) -> str:
    base_query = _build_retrieval_query(state)
    return f"job requirements internship role\n{base_query}".strip()


def _analyze_match_with_llm(state: GraphState, chat_fn: ChatFn) -> GraphState:
    candidate_snippets = state.get("candidate_evidence_snippets") or state.get("evidence_snippets", [])
    job_snippets = state.get("job_requirement_snippets", [])
    snippets = _combine_snippets(candidate_snippets, job_snippets)
    if not snippets:
        return analyze_match(state)

    prompt = f"""
User question:
{state.get("user_query", "")}

Selected role:
{state.get("selected_role", "")}

Candidate evidence:
{_format_evidence_for_prompt(candidate_snippets)}

Job requirements:
{_format_evidence_for_prompt(job_snippets)}

Return only valid JSON with this shape:
{{
  "fit_score": 0-100,
  "strengths": ["specific strengths supported by evidence"],
  "gaps": ["missing or weak areas"],
  "recommendation": "one concise next recommendation"
}}

Compare candidate evidence against job requirements. Use only the provided evidence. Do not invent experiences.
"""
    raw_response = chat_fn(prompt)
    parsed = _parse_json_object(raw_response)
    result = MatchResult.model_validate(parsed)
    return result.model_dump()


def _audit_evidence_with_llm(state: GraphState, chat_fn: ChatFn) -> GraphState:
    prompt = f"""
Evidence Auditor Agent

Your job is quality control, not answer generation. Check whether each match-analysis claim is grounded in the retrieved evidence.

Strength claims:
{_format_evidence_for_prompt(state.get("strengths", []))}

Gap claims:
{_format_evidence_for_prompt(state.get("gaps", []))}

Recommendation:
{state.get("recommendation", "")}

Candidate evidence:
{_format_chunks_for_audit_prompt(state.get("candidate_chunks", []), state.get("candidate_evidence_snippets", []))}

Job requirements:
{_format_chunks_for_audit_prompt(state.get("job_chunks", []), state.get("job_requirement_snippets", []))}

Return only valid JSON matching this shape:
{{
  "supported_strengths": ["strength claims directly supported by evidence"],
  "unsupported_strengths": ["strength claims not directly supported by evidence"],
  "supported_gaps": ["gap claims directly supported by evidence"],
  "unsupported_gaps": ["gap claims not directly supported by evidence"],
  "audit_notes": ["concise caveats about evidence quality"],
  "evidence_confidence_score": 0-100
}}

Use only the provided evidence. If a claim is plausible but not directly stated, mark it unsupported or add an audit note.
"""
    raw_response = chat_fn(prompt)
    parsed = _parse_json_object(raw_response)
    result = EvidenceAuditResult.model_validate(parsed)
    return result.model_dump()


def _revise_match_with_llm(state: GraphState, chat_fn: ChatFn) -> GraphState:
    prompt = f"""
Revision Agent

Revise the match analysis after an evidence audit. Keep only claims grounded in supported strengths and supported gaps. Remove or soften unsupported claims.

Original fit score: {state.get("fit_score", 0)}

Original strengths:
{_format_evidence_for_prompt(state.get("strengths", []))}

Original gaps:
{_format_evidence_for_prompt(state.get("gaps", []))}

Original recommendation:
{state.get("recommendation", "")}

Supported strengths:
{_format_evidence_for_prompt(state.get("supported_strengths", []))}

Unsupported strengths:
{_format_evidence_for_prompt(state.get("unsupported_strengths", []))}

Supported gaps:
{_format_evidence_for_prompt(state.get("supported_gaps", []))}

Unsupported gaps:
{_format_evidence_for_prompt(state.get("unsupported_gaps", []))}

Audit notes:
{_format_evidence_for_prompt(state.get("audit_notes", []))}

Return only valid JSON with this shape:
{{
  "fit_score": 0-100,
  "strengths": ["revised strengths supported by evidence"],
  "gaps": ["revised gaps supported by evidence"],
  "recommendation": "one concise revised recommendation"
}}

Use only audit-supported claims. Do not invent new experiences.
"""
    raw_response = chat_fn(prompt)
    parsed = _parse_json_object(raw_response)
    result = MatchResult.model_validate(parsed)
    return result.model_dump()


def _generate_actions_with_llm(state: GraphState, chat_fn: ChatFn) -> GraphState:
    prompt = f"""
Selected role:
{state.get("selected_role", "")}

Fit score: {state.get("fit_score", 0)}

Strengths:
{_format_evidence_for_prompt(state.get("strengths", []))}

Gaps:
{_format_evidence_for_prompt(state.get("gaps", []))}

Recommendation:
{state.get("recommendation", "")}

Evidence snippets:
{_format_evidence_for_prompt(state.get("evidence_snippets", []))}

Return only valid JSON matching this shape:
{{
  "next_steps": ["specific next steps for improving this internship application"],
  "cv_summary_rewrite": "a concise rewritten CV summary tailored to the role",
  "outreach_message": "a concise recruiter outreach message",
  "interview_questions": ["likely interview questions to prepare"]
}}

Use only the provided analysis and evidence. Do not invent experiences.
"""
    raw_response = chat_fn(prompt)
    parsed = _parse_json_object(raw_response)
    result = ActionResult.model_validate(parsed)
    return result.model_dump()


def _format_evidence_for_prompt(snippets: list[str]) -> str:
    return "\n\n".join(f"Evidence {index}: {snippet}" for index, snippet in enumerate(snippets, start=1))


def _format_chunks_for_audit_prompt(chunks: list[dict], fallback_snippets: list[str]) -> str:
    if chunks:
        lines = []
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            filename = metadata.get("filename", "unknown source")
            source_type = metadata.get("source_type", "unknown type")
            role_name = metadata.get("role_name", "")
            chunk_index = metadata.get("chunk_index", "unknown")
            source_label = " | ".join(
                part for part in [filename, source_type, role_name, f"chunk {chunk_index}"] if part
            )
            lines.append(f"Evidence {index} ({source_label}): {chunk.get('page_content', '')}")
        return "\n\n".join(lines)
    return _format_evidence_for_prompt(fallback_snippets)


def _build_audit_evidence_text(state: GraphState) -> str:
    chunk_text = [
        chunk.get("page_content", "")
        for chunk in _combine_retrieved_chunks(state.get("candidate_chunks", []), state.get("job_chunks", []))
    ]
    snippets = _combine_snippets(state.get("candidate_evidence_snippets", []), state.get("job_requirement_snippets", []))
    all_text = [*chunk_text, *snippets, *state.get("evidence_snippets", [])]
    return " ".join(all_text).lower()


def _partition_supported_claims(claims: list[str], evidence_text: str) -> tuple[list[str], list[str]]:
    supported = []
    unsupported = []
    for claim in claims:
        if _claim_supported_by_evidence(claim, evidence_text):
            supported.append(claim)
        else:
            unsupported.append(claim)
    return supported, unsupported


def _claim_supported_by_evidence(claim: str, evidence_text: str) -> bool:
    tokens = _meaningful_tokens(claim)
    if not tokens:
        return False
    matched = [token for token in tokens if token in evidence_text]
    return bool(matched) and len(matched) / len(tokens) >= 0.5


def _revised_fit_score(state: GraphState, strengths: list[str], gaps: list[str]) -> int:
    if not strengths:
        return min(state.get("fit_score", 0), 50)
    return max(0, min(95, 45 + len(strengths) * 10 - len(gaps) * 5))


def _revised_recommendation(strengths: list[str], gaps: list[str]) -> str:
    if strengths and gaps:
        return "Proceed cautiously, emphasizing supported strengths while addressing the audited gaps."
    if strengths:
        return "Proceed with the application, emphasizing only the evidence-supported strengths."
    return "Do not rely on the original match claims until stronger supporting evidence is available."


def _meaningful_tokens(text: str) -> list[str]:
    stopwords = {
        "and",
        "are",
        "but",
        "evidence",
        "experience",
        "for",
        "from",
        "missing",
        "none",
        "not",
        "strong",
        "supported",
        "the",
        "was",
        "weak",
        "with",
    }
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 3 and token not in stopwords
    ]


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


def _serialize_document(document: Document) -> dict:
    return {
        "page_content": document.page_content,
        "metadata": dict(document.metadata),
    }


def _filter_documents_by_source_type(documents: list[Document], allowed_source_types: set[str]) -> list[Document]:
    return [
        document
        for document in documents
        if document.metadata.get("source_type") in allowed_source_types
    ]


def _combine_retrieved_chunks(candidate_chunks: list[dict], job_chunks: list[dict]) -> list[dict]:
    return [*candidate_chunks, *job_chunks]


def _combine_snippets(candidate_snippets: list[str], job_snippets: list[str]) -> list[str]:
    return [*candidate_snippets, *job_snippets]


def _group_job_chunks_by_role(job_chunks: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for chunk in job_chunks:
        metadata = chunk.get("metadata", {})
        role_key = metadata.get("role_name") or metadata.get("filename") or "Unknown role"
        groups.setdefault(role_key, []).append(chunk)
    return groups


def _display_role_name(role_key: str, role_chunks: list[dict]) -> str:
    for chunk in role_chunks:
        role_name = chunk.get("metadata", {}).get("role_name")
        if role_name:
            return role_name
    return role_key


def _detect_strengths(text: str) -> list[str]:
    checks = {
        "SQL or analytics evidence": ["sql", "analytics", "dashboard"],
        "Frontend or product-building evidence": ["react", "frontend", "streamlit", "ui"],
        "Stakeholder communication evidence": ["stakeholder", "presentation", "communicat"],
        "Project ownership evidence": ["built", "led", "owned", "created"],
    }
    return [label for label, keywords in checks.items() if any(keyword in text for keyword in keywords)]


def _detect_gaps(text: str) -> list[str]:
    checks = {
        "cloud deployment": ["aws", "azure", "gcp", "cloud"],
        "experimentation": ["a/b", "experiment", "hypothesis"],
        "production monitoring": ["monitoring", "observability", "logging"],
    }
    return [label for label, keywords in checks.items() if not any(keyword in text for keyword in keywords)]
