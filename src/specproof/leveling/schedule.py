"""Deterministic schedule, delivery date, float, and quote-validity assessment."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal, Optional

from dateutil import parser as date_parser

from specproof.schemas import BidSummary, ProjectContext, ScheduleAssessment


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date_parser.parse(s).date()
    except Exception:
        return None


def assess_bid_schedule(
    bid: BidSummary,
    ctx: ProjectContext,
    default_award_offset_days: int = 14,
) -> ScheduleAssessment:
    """Compute estimated delivery date and float_days deterministically in code."""
    need_by = _parse_date(ctx.need_by_date)
    if need_by is None:
        raise ValueError(f"Invalid need_by_date in ProjectContext: '{ctx.need_by_date}'")

    assumptions: list[str] = []
    award_dt = _parse_date(ctx.assumed_award_date)
    if award_dt is None:
        award_dt = date.today() + timedelta(days=default_award_offset_days)
        assumptions.append(
            f"Assumed award date defaulted to today + {default_award_offset_days} days ({award_dt.isoformat()})."
        )
    else:
        assumptions.append(f"Used caller-provided assumed award date ({award_dt.isoformat()}).")

    lead_cits = list(bid.lead_time_citations)
    has_verified_lt = any(c.verified for c in lead_cits)

    if bid.lead_time_weeks is None:
        assumptions.append("Bid did not state a verifiable manufacturing lead time.")
        return ScheduleAssessment(
            bid_id=bid.bid_id,
            need_by_date=need_by.isoformat(),
            assumed_award_date=award_dt.isoformat(),
            estimated_delivery_date=None,
            float_days=None,
            risk="unknown",
            assumptions=assumptions,
            citations=lead_cits,
        )

    if not has_verified_lt:
        assumptions.append("Lead time has no verified document citation [unverified].")

    lead_days = round(bid.lead_time_weeks * 7)
    if bid.lead_time_basis == "from_approved_submittals":
        if ctx.approval_duration_days is None:
            assumptions.append(
                f"Lead time ({bid.lead_time_weeks:g} weeks) starts from approved submittals, "
                "and approval_duration_days was not provided -> delivery date unknown."
            )
            return ScheduleAssessment(
                bid_id=bid.bid_id,
                need_by_date=need_by.isoformat(),
                assumed_award_date=award_dt.isoformat(),
                estimated_delivery_date=None,
                float_days=None,
                risk="unknown",
                assumptions=assumptions,
                citations=lead_cits,
            )
        assumptions.append(
            f"Added caller-provided {ctx.approval_duration_days} days for submittal preparation & approval "
            f"before {bid.lead_time_weeks:g}-week ({lead_days}-day) manufacturing lead time."
        )
        total_days = ctx.approval_duration_days + lead_days
    elif bid.lead_time_basis == "from_order":
        assumptions.append(
            f"Lead time ({bid.lead_time_weeks:g} weeks / {lead_days} days) measured from purchase order / award."
        )
        total_days = lead_days
    else:
        assumptions.append(
            f"Lead time basis unspecified in bid; provisionally assumed {bid.lead_time_weeks:g} weeks ({lead_days} days) from award."
        )
        total_days = lead_days

    est_delivery = award_dt + timedelta(days=total_days)
    float_days = (need_by - est_delivery).days

    risk: Literal["low", "medium", "high", "unknown"]
    if float_days < ctx.float_medium_risk_days:
        risk = "high"
    elif float_days < ctx.float_low_risk_days:
        risk = "medium"
    else:
        risk = "low"

    return ScheduleAssessment(
        bid_id=bid.bid_id,
        need_by_date=need_by.isoformat(),
        assumed_award_date=award_dt.isoformat(),
        estimated_delivery_date=est_delivery.isoformat(),
        float_days=float_days,
        risk=risk,
        assumptions=assumptions,
        citations=lead_cits,
    )

