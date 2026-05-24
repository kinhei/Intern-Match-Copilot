from pydantic import BaseModel, Field


class MatchResult(BaseModel):
    fit_score: int = Field(ge=0, le=100)
    strengths: list[str]
    gaps: list[str]
    recommendation: str


class ActionResult(BaseModel):
    next_steps: list[str]
    cv_summary_rewrite: str = ""
    outreach_message: str = ""
    interview_questions: list[str] = Field(default_factory=list)


class EvidenceAuditResult(BaseModel):
    supported_strengths: list[str] = Field(default_factory=list)
    unsupported_strengths: list[str] = Field(default_factory=list)
    supported_gaps: list[str] = Field(default_factory=list)
    unsupported_gaps: list[str] = Field(default_factory=list)
    audit_notes: list[str] = Field(default_factory=list)
    evidence_confidence_score: int = Field(ge=0, le=100)


class RoleRanking(BaseModel):
    role_name: str
    fit_score: int = Field(ge=0, le=100)
    top_strengths: list[str] = Field(default_factory=list)
    top_gaps: list[str] = Field(default_factory=list)
    recommendation: str = ""
