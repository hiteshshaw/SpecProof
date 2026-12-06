"""Versioned Pydantic v2 schemas shared across SpecProof specialists, CLI, and MCP."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "1.0"


class Status(str, Enum):
    complies = "complies"
    deviates = "deviates"
    missing = "missing"
    needs_human_review = "needs_human_review"


class ReviewReason(str, Enum):
    low_confidence = "low_confidence"
    citation_unverified = "citation_unverified"
    numeric_conflict = "numeric_conflict"
    ambiguous_requirement = "ambiguous_requirement"
    unresolved_placeholder = "unresolved_placeholder"
    low_text_quality = "low_text_quality"          # scanned/garbled page
    judge_verifier_disagreement = "judge_verifier_disagreement"
    conflicting_evidence = "conflicting_evidence"
    brand_substitution = "brand_substitution"
    evidence_not_subject_specific = "evidence_not_subject_specific"
    possible_retrieval_miss = "possible_retrieval_miss"
    partial_evidence = "partial_evidence"
    provider_error = "provider_error"
    other = "other"


class Citation(BaseModel):
    doc_id: str
    doc_name: str
    page: int = Field(ge=1)          # 1-indexed
    quote: str                       # verbatim, verified
    chunk_id: Optional[str] = None
    verified: bool                   # quote found on that page by code
    match_ratio: float = Field(ge=0.0, le=1.0)


class ConditionResult(BaseModel):
    condition_id: str
    requirement_id: str
    text: str                        # atomic condition in plain words
    kind: Literal["numeric", "standard", "boolean", "deliverable", "schedule", "text"]
    mandatory: bool                  # shall/must vs should/may
    attribute: Optional[str] = None  # normalized attribute name (numeric kind)
    operator: Optional[Literal[">=", "<=", "==", "between", "in", "present"]] = None
    required_value: Optional[str] = None
    required_unit: Optional[str] = None
    found_value: Optional[str] = None
    found_unit: Optional[str] = None
    status: Status
    evidence_strength: Optional[Literal["direct", "supplier_claim", "inferential"]] = None
    spec_citation: Citation
    supplier_citations: list[Citation] = []
    reasoning: str                   # 1-2 sentences, no outside knowledge
    confidence: float = Field(ge=0, le=1)
    review_reasons: list[ReviewReason] = []
    absence_checked: bool = False
    absence_search_terms: list[str] = []
    duplicates: list[str] = []


class RequirementResult(BaseModel):
    requirement_id: str
    spec_section: Optional[str] = None     # e.g. "2.1.3"
    text: str
    mandatory: bool
    status: Status                          # rolled up from conditions
    conditions: list[ConditionResult]
    confidence: float = Field(ge=0, le=1)
    review_reasons: list[ReviewReason] = []


class SkippedParagraph(BaseModel):
    paragraph_id: str
    spec_section: Optional[str] = None
    page: int = Field(ge=1)
    text_snippet: str
    reason: str


class ComplianceReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    generated_at: str
    spec_doc_id: str
    supplier_doc_id: str
    requirements: list[RequirementResult]
    skipped_paragraphs: list[SkippedParagraph] = []
    summary: dict[str, Any]                 # counts per status, coverage, abstain_rate
    model_info: dict[str, Any]
    cost_latency: dict[str, Any]            # tokens in/out, seconds, paid-equivalent cost estimate
    warnings: list[str] = []
    trace_path: Optional[str] = None


# ---- Bid leveling ----
class ScopeState(str, Enum):
    included = "included"
    excluded = "excluded"
    qualified = "qualified"          # included with condition/qualification
    not_stated = "not_stated"
    needs_human_review = "needs_human_review"


class ScopeCell(BaseModel):
    scope_item_id: str
    bid_id: str
    state: ScopeState
    note: Optional[str] = None
    citations: list[Citation] = []
    confidence: float = Field(ge=0, le=1)
    review_reasons: list[str] = []
    absence_checked: bool = False
    absence_search_terms: list[str] = []


class BidSummary(BaseModel):
    bid_id: str
    vendor_name: Optional[str] = None        # only if literally in document
    base_price: Optional[float] = None
    currency: Optional[str] = None
    price_citations: list[Citation] = []
    lead_time_weeks: Optional[float] = None
    lead_time_basis: Optional[Literal["from_order", "from_approved_submittals", "unspecified"]] = None
    lead_time_citations: list[Citation] = []
    quote_valid_until: Optional[str] = None  # ISO date if stated
    delivery_terms: Optional[str] = None
    payment_terms: Optional[str] = None
    escalation_clause: Optional[bool] = None
    alternates: list[dict[str, Any]] = []
    compliance_summary: dict[str, Any]       # counts from ComplianceReport
    open_questions: list[str] = []


class ScheduleAssessment(BaseModel):
    bid_id: str
    need_by_date: str
    assumed_award_date: str
    estimated_delivery_date: Optional[str] = None
    float_days: Optional[int] = None         # negative = late
    risk: Literal["low", "medium", "high", "unknown"]
    assumptions: list[str]                   # always list the assumptions used
    citations: list[Citation] = []


class RiskFlag(BaseModel):
    bid_id: str
    category: Literal["compliance", "scope_gap", "schedule", "commercial", "documentation"]
    severity: Literal["low", "medium", "high"]
    description: str
    citations: list[Citation] = []
    confidence: float = Field(ge=0, le=1)


class Recommendation(BaseModel):
    decision: Literal["recommend_award", "recommend_with_conditions", "no_recommendation_human_review"]
    ranked_bids: list[dict[str, Any]]        # bid_id, rank, rationale, blocking_issues
    reasons: list[str]
    conditions_to_resolve: list[str]
    policy_rule_fired: str = ""
    confidence: float = Field(ge=0, le=1)


class ClarificationRequest(BaseModel):
    bid_id: str
    question: str
    related_flag: Optional[str] = None
    priority: Literal["high", "medium", "low"] = "medium"


class LevelingReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    generated_at: str
    project_context: dict[str, Any]
    bids: list[BidSummary]
    scope_matrix: list[ScopeCell]
    scope_items: list[dict[str, Any]]        # id, label, source (spec section or checklist)
    schedule: list[ScheduleAssessment]
    risk_flags: list[RiskFlag]
    recommendation: Recommendation
    clarifications: list[ClarificationRequest]
    skipped_paragraphs_count: int = 0
    skipped_paragraphs: list[SkippedParagraph] = []
    model_info: dict[str, Any]
    cost_latency: dict[str, Any]
    warnings: list[str] = []
    trace_path: Optional[str] = None


# ---- Internal Document IR, Extraction, & MCP Input/Output Contracts ----

class TextBlock(BaseModel):
    block_id: str
    text: str
    bbox: Optional[list[float]] = None


class TableIR(BaseModel):
    table_id: str
    page: int
    headers: list[str] = []
    rows: list[list[str]] = []
    markdown: str = ""


class PageIR(BaseModel):
    page_number: int = Field(ge=1)
    raw_text: str
    normalized_text: str
    blocks: list[TextBlock] = []
    tables: list[TableIR] = []
    low_text_quality: bool = False
    ocr_used: bool = False


class DocumentIR(BaseModel):
    doc_id: str
    doc_name: str
    source_path: str
    file_type: Literal["pdf", "docx", "txt"]
    pages: list[PageIR]
    warnings: list[str] = []


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int
    section_path: Optional[str] = None
    is_table: bool = False
    text: str
    raw_text: str


class SpecParagraph(BaseModel):
    paragraph_id: str
    section_path: str
    part: Optional[str] = None
    page: int
    text: str
    modality: Literal["shall", "should", "may", "informational"]
    has_unresolved_placeholder: bool = False
    placeholders: list[str] = []
    is_reference_list: bool = False


class AtomicConditionDraft(BaseModel):
    text: str
    kind: Literal["numeric", "standard", "boolean", "deliverable", "schedule", "text"]
    mandatory: bool
    attribute: Optional[str] = None
    operator: Optional[Literal[">=", "<=", "==", "between", "in", "present"]] = None
    required_value: Optional[str] = None
    required_unit: Optional[str] = None
    source_span: str

    @field_validator("operator", mode="before")
    @classmethod
    def _normalize_operator(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip()
            if s == "=":
                return "=="
            if s in ("null", "none", ""):
                return None
            return s
        return v

    @field_validator("required_value", mode="before")
    @classmethod
    def _coerce_required_value(cls, v: Any) -> Any:
        if v is None:
            return None
        return str(v)


class ConditionListDraft(BaseModel):
    conditions: list[AtomicConditionDraft] = []


class AtomicCondition(BaseModel):
    condition_id: str
    requirement_id: str
    spec_section: str
    text: str
    kind: Literal["numeric", "standard", "boolean", "deliverable", "schedule", "text"]
    mandatory: bool
    attribute: Optional[str] = None
    operator: Optional[Literal[">=", "<=", "==", "between", "in", "present"]] = None
    required_value: Optional[str] = None
    required_unit: Optional[str] = None
    spec_citation: Citation
    has_unresolved_placeholder: bool = False
    duplicates: list[str] = []


class SpecRequirement(BaseModel):
    requirement_id: str
    spec_section: str
    page: int
    text: str
    mandatory: bool
    has_unresolved_placeholder: bool = False
    conditions: list[AtomicCondition] = []


class RequirementsList(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    generated_at: str
    spec_doc_id: str
    spec_doc_name: str
    requirements: list[SpecRequirement]
    skipped_count: int = 0
    skipped_paragraphs: list[SkippedParagraph] = []
    merged_duplicates_count: int = 0
    model_info: dict[str, Any] = {}
    cost_latency: dict[str, Any] = {}
    warnings: list[str] = []
    trace_path: Optional[str] = None


def _default_max_review_share() -> float:
    from specproof.config import get_settings

    return get_settings().max_review_share_for_award


class ComplianceOptions(BaseModel):
    max_requirements: Optional[int] = None
    abstain_threshold: Optional[float] = None
    enable_entailment_verifier: bool = True
    enable_self_consistency: bool = True
    use_dense: Optional[bool] = None
    retrieval_mode: Literal["A_top5", "B_top8", "C_multiquery_top8"] = "A_top5"
    concurrency: int = 1


class ProjectContext(BaseModel):
    need_by_date: str
    assumed_award_date: Optional[str] = None
    currency: str = "USD"
    budget: Optional[float] = None
    allowances: dict[str, float] = {}
    approval_duration_days: Optional[int] = None
    float_low_risk_days: int = 14
    float_medium_risk_days: int = 0
    price_tie_margin_pct: float = 0.03
    max_review_share_for_award: float = Field(default_factory=_default_max_review_share)


class JudgeLLMOutput(BaseModel):
    status: Status
    supporting_chunk_ids: list[str] = []
    evidence_ids: list[str] = []
    quote: str = ""
    reasoning: str
    self_confidence: float = Field(ge=0.0, le=1.0)
    review_reason: Optional[str] = None


class EntailmentLLMOutput(BaseModel):
    relation: Literal["supports", "contradicts", "neutral"]
    rationale: str


class ScopeClassificationLLMOutput(BaseModel):
    state: ScopeState
    quote: Optional[str] = None
    chunk_id: Optional[str] = None
    note: str = ""
    self_confidence: float = Field(ge=0.0, le=1.0)


class RationaleLLMOutput(BaseModel):
    reasons: list[str] = []

