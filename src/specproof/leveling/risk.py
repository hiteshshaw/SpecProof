"""Commercial, schedule, compliance, and scope-gap risk flag generator."""

from __future__ import annotations

from dateutil import parser as date_parser

from specproof.schemas import (
    BidSummary,
    ComplianceReport,
    RiskFlag,
    ScheduleAssessment,
    ScopeCell,
    ScopeState,
    Status,
)

_HIGH_CRITICAL_SCOPE = {
    "commissioning_startup",
    "factory_acceptance_test",
    "field_acceptance_test",
    "protection_relays",
    "ct_pt_metering",
    "delivery_freight",
}


def generate_risk_flags(
    bids: list[BidSummary],
    compliance_reports: dict[str, ComplianceReport],
    scope_cells: list[ScopeCell],
    scope_items: list[dict],
    schedules: list[ScheduleAssessment],
) -> list[RiskFlag]:
    """Generate traceable RiskFlag entries across all four Kaya leveling dimensions."""
    flags: list[RiskFlag] = []
    item_map = {item["id"]: item for item in scope_items}
    sched_map = {s.bid_id: s for s in schedules}

    for bid in bids:
        comp = compliance_reports.get(bid.bid_id)
        if comp:
            for req in comp.requirements:
                for cond in req.conditions:
                    if cond.status == Status.deviates:
                        flags.append(
                            RiskFlag(
                                bid_id=bid.bid_id,
                                category="compliance",
                                severity="high" if cond.mandatory else "medium",
                                description=(
                                    f"Spec deviation in {req.spec_section or req.requirement_id}: "
                                    f"{cond.text} — {cond.reasoning}"
                                ),
                                citations=[cond.spec_citation] + cond.supplier_citations,
                                confidence=cond.confidence,
                            )
                        )
                    elif cond.status == Status.missing and cond.mandatory:
                        cat = "documentation" if cond.kind == "deliverable" else "compliance"
                        flags.append(
                            RiskFlag(
                                bid_id=bid.bid_id,
                                category=cat,  # type: ignore[arg-type]
                                severity="medium",
                                description=(
                                    f"Missing mandatory requirement ({req.spec_section or req.requirement_id}): "
                                    f"{cond.text}"
                                ),
                                citations=[cond.spec_citation],
                                confidence=cond.confidence,
                            )
                        )
                    elif cond.status == Status.needs_human_review:
                        flags.append(
                            RiskFlag(
                                bid_id=bid.bid_id,
                                category="compliance",
                                severity="medium",
                                description=(
                                    f"Needs human review ({req.spec_section or req.requirement_id}): "
                                    f"{cond.text} ({', '.join(r.value for r in cond.review_reasons)})"
                                ),
                                citations=[cond.spec_citation] + cond.supplier_citations,
                                confidence=cond.confidence,
                            )
                        )

        # Scope gaps
        for cell in [c for c in scope_cells if c.bid_id == bid.bid_id]:
            item = item_map.get(cell.scope_item_id, {"label": cell.scope_item_id, "source": "generic_checklist"})
            is_spec = str(item.get("source", "")).startswith("spec")
            if cell.state == ScopeState.excluded:
                sev = "high" if cell.scope_item_id in _HIGH_CRITICAL_SCOPE or is_spec else "medium"
                flags.append(
                    RiskFlag(
                        bid_id=bid.bid_id,
                        category="scope_gap",
                        severity=sev,  # type: ignore[arg-type]
                        description=f"Explicitly excluded scope item '{item['label']}': {cell.note or ''}".strip(),
                        citations=cell.citations,
                        confidence=cell.confidence,
                    )
                )
            elif cell.state == ScopeState.qualified:
                flags.append(
                    RiskFlag(
                        bid_id=bid.bid_id,
                        category="scope_gap",
                        severity="medium",
                        description=f"Qualified scope item '{item['label']}': {cell.note or ''}".strip(),
                        citations=cell.citations,
                        confidence=cell.confidence,
                    )
                )
            elif cell.state == ScopeState.not_stated and is_spec:
                flags.append(
                    RiskFlag(
                        bid_id=bid.bid_id,
                        category="scope_gap",
                        severity="medium",
                        description=f"Spec-required scope item '{item['label']}' is not stated in bid (silence != included).",
                        citations=[],
                        confidence=cell.confidence,
                    )
                )
            elif cell.state == ScopeState.needs_human_review:
                reasons_s = ", ".join(cell.review_reasons) or "human_review"
                flags.append(
                    RiskFlag(
                        bid_id=bid.bid_id,
                        category="scope_gap",
                        severity="medium",
                        description=f"Scope item '{item['label']}' flagged ({reasons_s}): {cell.note or ''}".strip(),
                        citations=cell.citations,
                        confidence=cell.confidence,
                    )
                )

        # Schedule & quote validity
        sched = sched_map.get(bid.bid_id)
        if sched:
            if sched.risk == "high":
                flags.append(
                    RiskFlag(
                        bid_id=bid.bid_id,
                        category="schedule",
                        severity="high",
                        description=(
                            f"Delivery misses need-by date {sched.need_by_date} "
                            f"(estimated {sched.estimated_delivery_date}, float {sched.float_days} days)."
                        ),
                        citations=sched.citations,
                        confidence=0.95,
                    )
                )
            elif sched.risk in ("medium", "unknown"):
                flags.append(
                    RiskFlag(
                        bid_id=bid.bid_id,
                        category="schedule",
                        severity="medium",
                        description=(
                            f"Schedule risk '{sched.risk}': {'; '.join(sched.assumptions)}"
                        ),
                        citations=sched.citations,
                        confidence=0.85,
                    )
                )

            if bid.quote_valid_until:
                try:
                    val_dt = date_parser.parse(bid.quote_valid_until).date()
                    awd_dt = date_parser.parse(sched.assumed_award_date).date()
                    if val_dt < awd_dt:
                        flags.append(
                            RiskFlag(
                                bid_id=bid.bid_id,
                                category="commercial",
                                severity="high",
                                description=(
                                    f"Quote validity expires {val_dt.isoformat()} before assumed award date "
                                    f"{awd_dt.isoformat()}."
                                ),
                                citations=[],
                                confidence=0.95,
                            )
                        )
                except Exception:
                    pass

        # Commercial terms
        if bid.base_price is None:
            flags.append(
                RiskFlag(
                    bid_id=bid.bid_id,
                    category="commercial",
                    severity="high",
                    description="Base bid lump-sum price could not be verified.",
                    citations=[],
                    confidence=0.90,
                )
            )
        if bid.escalation_clause is True:
            flags.append(
                RiskFlag(
                    bid_id=bid.bid_id,
                    category="commercial",
                    severity="high",
                    description="Bid contains a price escalation clause exposing project to cost increases.",
                    citations=[],
                    confidence=0.90,
                )
            )
        if bid.delivery_terms and any(
            k in bid.delivery_terms.lower() for k in ("fob factory", "fob origin", "exw", "ex works")
        ):
            flags.append(
                RiskFlag(
                    bid_id=bid.bid_id,
                    category="commercial",
                    severity="medium",
                    description=f"Delivery terms '{bid.delivery_terms}' place freight/transit risk on buyer.",
                    citations=[],
                    confidence=0.88,
                )
            )
        if bid.alternates:
            flags.append(
                RiskFlag(
                    bid_id=bid.bid_id,
                    category="commercial",
                    severity="medium",
                    description=f"Bid includes {len(bid.alternates)} separate alternate/option item(s) requiring base-scope normalization.",
                    citations=[],
                    confidence=0.85,
                )
            )

    return flags

