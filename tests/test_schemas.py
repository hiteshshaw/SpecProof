"""Unit tests for SpecProof Pydantic v2 schemas (Section 8)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from specproof.schemas import (
    SCHEMA_VERSION,
    BidSummary,
    Citation,
    ComplianceReport,
    ConditionResult,
    LevelingReport,
    Recommendation,
    RequirementResult,
    ReviewReason,
    RiskFlag,
    ScheduleAssessment,
    ScopeCell,
    ScopeState,
    Status,
)


def _sample_citation(page: int = 2, verified: bool = True) -> Citation:
    return Citation(
        doc_id="abc123",
        doc_name="spec.pdf",
        page=page,
        quote="Rated continuous current shall be 2000 A.",
        chunk_id="abc123:2:0",
        verified=verified,
        match_ratio=1.0 if verified else 0.0,
    )


def test_compliance_report_roundtrip() -> None:
    cond = ConditionResult(
        condition_id="C-001",
        requirement_id="R-001",
        text="Continuous current >= 2000 A",
        kind="numeric",
        mandatory=True,
        attribute="continuous_current",
        operator=">=",
        required_value="2000",
        required_unit="A",
        found_value="1600",
        found_unit="A",
        status=Status.deviates,
        spec_citation=_sample_citation(page=4),
        supplier_citations=[_sample_citation(page=2)],
        reasoning="Supplier datasheet specifies 1600 A vs required 2000 A.",
        confidence=0.95,
        review_reasons=[],
    )
    req = RequirementResult(
        requirement_id="R-001",
        spec_section="2.1.A",
        text="Switchgear rated continuous current shall be 2000 A.",
        mandatory=True,
        status=Status.deviates,
        conditions=[cond],
        confidence=0.95,
    )
    report = ComplianceReport(
        run_id="run01",
        generated_at="2026-12-06T00:00:00Z",
        spec_doc_id="spec1",
        supplier_doc_id="sup1",
        requirements=[req],
        summary={"deviates": 1, "complies": 0, "missing": 0, "needs_human_review": 0},
        model_info={"primary_model": "mock"},
        cost_latency={"wall_seconds": 0.1},
    )
    assert report.schema_version == SCHEMA_VERSION
    dumped = report.model_dump_json()
    loaded = ComplianceReport.model_validate_json(dumped)
    assert loaded.requirements[0].conditions[0].status == Status.deviates


def test_leveling_report_roundtrip() -> None:
    report = LevelingReport(
        run_id="lvl01",
        generated_at="2026-12-06T00:00:00Z",
        project_context={"need_by_date": "2027-03-15"},
        bids=[
            BidSummary(
                bid_id="B1",
                vendor_name="Northwind Switchgear Co. (SYNTHETIC)",
                base_price=450000.0,
                currency="USD",
                lead_time_weeks=26.0,
                lead_time_basis="from_approved_submittals",
                compliance_summary={"complies": 5, "deviates": 0, "missing": 1},
            )
        ],
        scope_matrix=[
            ScopeCell(
                scope_item_id="commissioning",
                bid_id="B1",
                state=ScopeState.excluded,
                note="Explicitly excluded in clarifications.",
                citations=[_sample_citation(page=3)],
                confidence=0.92,
            )
        ],
        scope_items=[{"id": "commissioning", "label": "Startup & Commissioning", "source": "generic_checklist"}],
        schedule=[
            ScheduleAssessment(
                bid_id="B1",
                need_by_date="2027-03-15",
                assumed_award_date="2026-12-20",
                estimated_delivery_date=None,
                float_days=None,
                risk="unknown",
                assumptions=["Lead time is from approved submittals; approval duration not provided."],
            )
        ],
        risk_flags=[
            RiskFlag(
                bid_id="B1",
                category="scope_gap",
                severity="high",
                description="Startup & Commissioning excluded.",
                confidence=0.92,
            )
        ],
        recommendation=Recommendation(
            decision="no_recommendation_human_review",
            ranked_bids=[{"bid_id": "B1", "rank": 1, "rationale": "Only bid", "blocking_issues": ["commissioning excluded"]}],
            reasons=["Commissioning is excluded and approval duration is unknown."],
            conditions_to_resolve=["Confirm commissioning allowance and submittal approval timeline."],
            confidence=0.80,
        ),
        clarifications=[],
        model_info={"primary_model": "mock"},
        cost_latency={"wall_seconds": 0.2},
    )
    loaded = LevelingReport.model_validate_json(report.model_dump_json())
    assert loaded.scope_matrix[0].state == ScopeState.excluded


def test_schema_validation_bounds() -> None:
    with pytest.raises(ValidationError):
        Citation(
            doc_id="x",
            doc_name="x.pdf",
            page=0,  # must be >= 1
            quote="abc",
            verified=True,
            match_ratio=1.0,
        )
    with pytest.raises(ValidationError):
        ConditionResult(
            condition_id="C1",
            requirement_id="R1",
            text="t",
            kind="text",
            mandatory=True,
            status=Status.missing,
            spec_citation=_sample_citation(),
            reasoning="missing",
            confidence=1.5,  # must be <= 1
            review_reasons=[ReviewReason.low_confidence],
        )

