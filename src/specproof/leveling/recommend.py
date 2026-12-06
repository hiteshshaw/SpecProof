"""Deterministic bid normalization, ranking, recommendation, and supplier clarifications."""

from __future__ import annotations

import json
from typing import Any

from dateutil import parser as date_parser

from specproof.config import get_settings
from specproof.llm.client import LLMClient, LLMError
from specproof.schemas import (
    BidSummary,
    ClarificationRequest,
    ComplianceReport,
    ProjectContext,
    RationaleLLMOutput,
    Recommendation,
    RiskFlag,
    ScheduleAssessment,
    ScopeCell,
    ScopeState,
    Status,
)


def _normalize_bid_price(
    bid: BidSummary,
    bid_cells: list[ScopeCell],
    ctx: ProjectContext,
) -> dict[str, Any]:
    """Compute normalized price in code using only bid prices or caller-provided allowances."""
    if bid.base_price is None:
        return {
            "base_price": None,
            "adjusted_price": None,
            "allowance_total": 0.0,
            "price_verified": False,
            "price_citations": [],
            "arithmetic": "Base price missing",
            "unquantified_gaps": [],
            "used_allowances": False,
        }

    price_verified = any(c.verified for c in bid.price_citations)
    adjusted = bid.base_price
    allowance_total = 0.0
    verif_suffix = "" if price_verified else " [unverified]"
    parts = [f"base=${bid.base_price:,.2f}{verif_suffix}"]
    unquantified_gaps: list[str] = []
    used_allowances = False

    for cell in bid_cells:
        if cell.state == ScopeState.excluded:
            item_id = cell.scope_item_id
            if item_id in ctx.allowances:
                add_amt = float(ctx.allowances[item_id])
                adjusted += add_amt
                allowance_total += add_amt
                used_allowances = True
                parts.append(f"+ {item_id}=${add_amt:,.2f} (caller allowance)")
            else:
                # Check if bid itself gave a priced alternate matching item_id keywords
                matched_alt = next(
                    (
                        alt
                        for alt in bid.alternates
                        if alt.get("price") is not None
                        and item_id.replace("_", " ").split()[0] in str(alt.get("label", "")).lower()
                    ),
                    None,
                )
                if matched_alt:
                    add_amt = float(matched_alt["price"])
                    adjusted += add_amt
                    allowance_total += add_amt
                    parts.append(f"+ {item_id}=${add_amt:,.2f} (bid alternate)")
                else:
                    unquantified_gaps.append(item_id)

    label = " (using caller-provided allowances)" if used_allowances else ""
    return {
        "base_price": round(bid.base_price, 2),
        "adjusted_price": round(adjusted, 2),
        "allowance_total": round(allowance_total, 2),
        "price_verified": price_verified,
        "price_citations": [c.model_dump() for c in bid.price_citations],
        "arithmetic": " ".join(parts) + label,
        "unquantified_gaps": unquantified_gaps,
        "used_allowances": used_allowances,
    }


def _collect_blockers(
    bid: BidSummary,
    comp: ComplianceReport | None,
    sched: ScheduleAssessment | None,
    price_info: dict[str, Any],
) -> list[str]:
    blockers: list[str] = []
    if comp:
        dev_count = sum(
            1
            for r in comp.requirements
            for c in r.conditions
            if c.mandatory and c.status == Status.deviates
        )
        if dev_count > 0:
            blockers.append(f"{dev_count} mandatory spec deviation(s)")
    if sched and sched.float_days is not None and sched.float_days < 0:
        blockers.append(f"Negative schedule float ({sched.float_days} days)")
    if sched and bid.quote_valid_until:
        try:
            val_dt = date_parser.parse(bid.quote_valid_until).date()
            awd_dt = date_parser.parse(sched.assumed_award_date).date()
            if val_dt < awd_dt:
                blockers.append(f"Quote expired {val_dt.isoformat()} before award {awd_dt.isoformat()}")
        except Exception:
            pass
    if price_info["base_price"] is None:
        blockers.append("Missing verified base bid price")
    return blockers


def build_recommendation_and_clarifications(
    bids: list[BidSummary],
    compliance_reports: dict[str, ComplianceReport],
    scope_cells: list[ScopeCell],
    scope_items: list[dict[str, Any]],
    schedules: list[ScheduleAssessment],
    risk_flags: list[RiskFlag],
    ctx: ProjectContext,
    llm: LLMClient | None = None,
) -> tuple[Recommendation, list[ClarificationRequest]]:
    """Deterministically rank bids, decide award vs human review, and generate clarifications."""
    sched_map = {s.bid_id: s for s in schedules}
    item_label_map = {i["id"]: i["label"] for i in scope_items}

    scored_rows: list[dict[str, Any]] = []
    for bid in bids:
        bid_cells = [c for c in scope_cells if c.bid_id == bid.bid_id]
        comp = compliance_reports.get(bid.bid_id)
        sched = sched_map.get(bid.bid_id)
        price_info = _normalize_bid_price(bid, bid_cells, ctx)
        blockers = _collect_blockers(bid, comp, sched, price_info)

        gap_count = sum(1 for c in bid_cells if c.state in (ScopeState.excluded, ScopeState.not_stated))
        review_conds = (
            [
                c
                for r in comp.requirements
                for c in r.conditions
                if c.status == Status.needs_human_review
            ]
            if comp
            else []
        )
        review_count = (
            comp.summary.get("condition_status_counts", {}).get(Status.needs_human_review.value, 0)
            if comp
            else 0
        )
        total_conds = comp.summary.get("total_conditions", 0) if comp else 0
        scope_review_cells = [c for c in bid_cells if c.state == ScopeState.needs_human_review]

        blocking_unknowns: list[str] = []
        if sched is None or sched.risk == "unknown" or sched.float_days is None:
            blocking_unknowns.append("Delivery schedule / float unknown")
        if bid.quote_valid_until is None:
            blocking_unknowns.append("Quote validity expiration date unknown/unverified")
        if bid.base_price is not None and not price_info["price_verified"]:
            blocking_unknowns.append("Base bid price unverified")
        if bid.lead_time_weeks is not None and sched and not any(c.verified for c in sched.citations):
            blocking_unknowns.append("Lead time citation unverified")

        scored_rows.append(
            {
                "bid": bid,
                "bid_id": bid.bid_id,
                "vendor_name": bid.vendor_name or bid.bid_id,
                "award_ready": len(blockers) == 0,
                "blocking_issues": blockers,
                "blocking_unknowns": blocking_unknowns,
                "price_info": price_info,
                "adjusted_price": price_info["adjusted_price"],
                "sched": sched,
                "float_days": sched.float_days if sched else None,
                "schedule_risk": sched.risk if sched else "unknown",
                "gap_count": gap_count,
                "review_count": review_count,
                "review_conds": review_conds,
                "scope_review_cells": scope_review_cells,
                "total_conds": total_conds,
            }
        )

    def sort_key(r: dict[str, Any]) -> tuple[int, float, int, int]:
        ready_tier = 0 if r["award_ready"] else 1
        price_val = r["adjusted_price"] if r["adjusted_price"] is not None else float("inf")
        neg_float = -(r["float_days"] if r["float_days"] is not None else -9999)
        return (ready_tier, price_val, neg_float, r["gap_count"])

    scored_rows.sort(key=sort_key)

    ranked_bids: list[dict[str, Any]] = []
    for idx, r in enumerate(scored_rows, start=1):
        p_str = (
            f"${r['adjusted_price']:,.2f}" if r["adjusted_price"] is not None else "Unpriced"
        )
        unq = r["price_info"]["unquantified_gaps"]
        unq_note = f"; unquantified excluded gap(s): {', '.join(unq)}" if unq else ""
        flt = f"{r['float_days']}d float" if r["float_days"] is not None else "unknown float"
        rationale = (
            f"{r['vendor_name']}: {p_str} ({r['price_info']['arithmetic']}), "
            f"{flt}, {r['gap_count']} scope gap(s){unq_note}."
        )
        ranked_bids.append(
            {
                "bid_id": r["bid_id"],
                "vendor_name": r["vendor_name"],
                "rank": idx,
                "award_ready": r["award_ready"],
                "base_price": r["price_info"]["base_price"],
                "adjusted_price": r["adjusted_price"],
                "price_verified": r["price_info"]["price_verified"],
                "price_citations": r["price_info"]["price_citations"],
                "price_arithmetic": r["price_info"]["arithmetic"],
                "unquantified_gaps": unq,
                "float_days": r["float_days"],
                "schedule_citations": [c.model_dump() for c in (r["sched"].citations if r["sched"] else [])],
                "rationale": rationale,
                "blocking_issues": r["blocking_issues"],
            }
        )

    award_ready = [r for r in scored_rows if r["award_ready"]]
    conditions_to_resolve: list[str] = []
    reasons: list[str] = []
    max_review_share = (
        ctx.max_review_share_for_award
        if ctx.max_review_share_for_award is not None
        else get_settings().max_review_share_for_award
    )
    policy_rule_fired = ""

    if not award_ready:
        decision = "no_recommendation_human_review"
        policy_summary_line = "No award recommendation: resolve the hard blocking issues below before issuing a PO."
        policy_rule_fired = (
            "no_recommendation_human_review: No award-ready bid (all bids have unresolved hard blockers)."
        )
        reasons.append(policy_summary_line)
        reasons.append("No bid is currently award-ready without resolving hard technical, schedule, or validity blockers.")
        for r in scored_rows:
            for b in r["blocking_issues"]:
                conditions_to_resolve.append(f"{r['bid_id']} ({r['vendor_name']}): {b}")
        rec_conf = 0.88
    else:
        top = award_ready[0]
        review_share = (top["review_count"] / top["total_conds"]) if top["total_conds"] > 0 else 0.0
        high_review_share = review_share > max_review_share
        close_tie = False
        if len(award_ready) >= 2 and top["adjusted_price"] and award_ready[1]["adjusted_price"]:
            diff_pct = abs(award_ready[1]["adjusted_price"] - top["adjusted_price"]) / max(
                top["adjusted_price"], 1.0
            )
            if diff_pct <= ctx.price_tie_margin_pct:
                close_tie = True

        if top["blocking_unknowns"]:
            decision = "no_recommendation_human_review"
            policy_summary_line = "No award recommendation: resolve the blocking unknown/unverified items below before issuing a PO."
            policy_rule_fired = (
                "no_recommendation_human_review: Leading award-ready bid has unknown/unverified blocking "
                f"dimension(s): {'; '.join(top['blocking_unknowns'])}."
            )
            for bu in top["blocking_unknowns"]:
                conditions_to_resolve.append(f"{top['bid_id']}: {bu}")
            if high_review_share:
                conditions_to_resolve.append(
                    f"{top['bid_id']}: {top['review_count']}/{top['total_conds']} ({review_share:.1%} > {max_review_share:.0%}) compliance conditions require human review."
                )
            reasons.append(policy_summary_line)
            reasons.append(
                f"Leading bid {top['bid_id']} has blocking unknown/unverified item(s) requiring human review ({'; '.join(top['blocking_unknowns'])})."
            )
            rec_conf = 0.62
        elif close_tie:
            decision = "no_recommendation_human_review"
            policy_summary_line = "No award recommendation: top bids are within price tie margin; estimator review required before issuing a PO."
            policy_rule_fired = (
                f"no_recommendation_human_review: Top two award-ready bids ({award_ready[0]['bid_id']} and {award_ready[1]['bid_id']}) "
                f"are within price_tie_margin_pct={ctx.price_tie_margin_pct:.1%}."
            )
            conditions_to_resolve.append(
                f"Top two award-ready bids ({award_ready[0]['bid_id']} and {award_ready[1]['bid_id']}) "
                f"are within {ctx.price_tie_margin_pct*100:.1f}% adjusted price."
            )
            reasons.append(policy_summary_line)
            reasons.append("Top bids are within configured price tie margin; estimator review required.")
            rec_conf = 0.72
        elif high_review_share or top["price_info"]["unquantified_gaps"] or top["gap_count"] > 0 or top["scope_review_cells"]:
            decision = "recommend_with_conditions"
            policy_summary_line = "Conditional award: resolve the conditions below before issuing the PO."
            policy_rule_fired = (
                f"recommend_with_conditions: Leading award-ready bid {top['bid_id']} passed all blocking checks "
                f"(schedule float={top['float_days']}d, valid quote, verified price), with non-blocking items to resolve before award "
                f"(review_share={review_share:.1%}, threshold={max_review_share:.0%}, scope_gaps={top['gap_count']}, scope_reviews={len(top['scope_review_cells'])})."
            )
            # Mandatory unresolved requirements FIRST in conditions_to_resolve
            sorted_review_conds = sorted(
                top["review_conds"],
                key=lambda c: (0 if c.mandatory else 1, 0 if c.kind in ("numeric", "standard") else 1),
            )
            for cond in sorted_review_conds:
                rs_s = ", ".join(r.value for r in cond.review_reasons) or "needs_human_review"
                req_tag = "mandatory" if cond.mandatory else "advisory"
                conditions_to_resolve.append(
                    f"{top['bid_id']} {req_tag} compliance review [{rs_s}]: {cond.text}"
                )
            for sc in top["scope_review_cells"]:
                lbl = item_label_map.get(sc.scope_item_id, sc.scope_item_id)
                conditions_to_resolve.append(
                    f"{top['bid_id']} scope review [{', '.join(sc.review_reasons)}]: {lbl}"
                )
            for g in top["price_info"]["unquantified_gaps"]:
                conditions_to_resolve.append(
                    f"{top['bid_id']}: Quantify/add excluded item '{item_label_map.get(g, g)}'."
                )
            if top["gap_count"] > len(top["price_info"]["unquantified_gaps"]):
                conditions_to_resolve.append(
                    f"{top['bid_id']}: Confirm {top['gap_count']} unstated/excluded scope item(s) in clarification."
                )
            reasons.append(policy_summary_line)
            reasons.append(
                f"Recommend {top['bid_id']} ({top['vendor_name']}) at ${top['adjusted_price']:,.2f} adjusted "
                f"subject to resolving {len(conditions_to_resolve)} non-blocking condition(s) before award."
            )
            rec_conf = 0.80
        else:
            decision = "recommend_award"
            policy_summary_line = "Unconditional award: clear best bid meets all mandatory requirements within the review threshold."
            policy_rule_fired = (
                f"recommend_award: Clear best award-ready bid {top['bid_id']} has zero blocking unknowns, "
                f"review_share={review_share:.1%} <= {max_review_share:.0%}, and zero open scope gaps."
            )
            reasons.append(policy_summary_line)
            reasons.append(
                f"Recommend awarding to {top['bid_id']} ({top['vendor_name']}) at ${top['adjusted_price']:,.2f} "
                f"with zero blocking issues (review share {review_share:.1%} <= {max_review_share:.0%})."
            )
            rec_conf = 0.92

    # Ensure every bid with unknown schedule is recorded in conditions_to_resolve
    for r in scored_rows:
        if r["schedule_risk"] == "unknown":
            msg = (
                f"{r['bid_id']}: Delivery schedule unknown (confirm submittal approval duration / firm delivery date)."
            )
            if msg not in conditions_to_resolve:
                conditions_to_resolve.append(msg)

    # Optional LLM phrasing ONLY from deterministic structured facts (always keep policy_summary_line first)
    if llm is not None and ranked_bids:
        try:
            facts = {
                "decision": decision,
                "policy_rule_fired": policy_rule_fired,
                "ranked_bids": ranked_bids[:3],
                "conditions_to_resolve": conditions_to_resolve[:5],
            }
            phrased = llm.chat_json(
                "rationale_phrasing",
                {"facts_json": json.dumps(facts, indent=2)},
                RationaleLLMOutput,
                max_tokens=300,
            )
            if phrased.reasons:
                reasons = [policy_summary_line] + [
                    ln for ln in phrased.reasons if policy_summary_line not in ln
                ]
        except LLMError:
            pass

    # Collapse generic_checklist items where EVERY bid is not_stated and spec does not mention the item
    collapsed_generic_ids: set[str] = set()
    collapsed_generic_labels: list[str] = []
    for item in scope_items:
        if str(item.get("source", "")) == "generic_checklist":
            item_cells = [c for c in scope_cells if c.scope_item_id == item["id"]]
            if item_cells and all(c.state == ScopeState.not_stated for c in item_cells):
                collapsed_generic_ids.add(item["id"])
                collapsed_generic_labels.append(item["label"])

    # Build targeted clarification questions per bid
    clarifications: list[ClarificationRequest] = []
    seen_q: set[tuple[str, str]] = set()
    for bid in bids:
        sched = sched_map.get(bid.bid_id)
        if sched and sched.risk == "unknown":
            reason_s = "; ".join(sched.assumptions[-1:]) if sched.assumptions else "unknown delivery schedule"
            q_sched = (
                f"Confirm submittal approval duration and commit to a firm delivery date "
                f"(schedule currently unknown: {reason_s})."
            )
            key_s = (bid.bid_id, q_sched)
            if key_s not in seen_q:
                seen_q.add(key_s)
                clarifications.append(
                    ClarificationRequest(
                        bid_id=bid.bid_id,
                        question=q_sched,
                        related_flag="schedule",
                        priority="high",
                    )
                )

        for cell in scope_cells:
            if cell.bid_id != bid.bid_id or cell.scope_item_id in collapsed_generic_ids:
                continue
            lbl = item_label_map.get(cell.scope_item_id, cell.scope_item_id)
            if cell.state == ScopeState.excluded:
                q = f"Confirm add-price to include '{lbl}', which is currently excluded."
                key = (bid.bid_id, q)
                if key not in seen_q:
                    seen_q.add(key)
                    clarifications.append(
                        ClarificationRequest(
                            bid_id=bid.bid_id, question=q, related_flag="scope_gap", priority="medium"
                        )
                    )
            elif cell.state == ScopeState.qualified:
                q = f"Clarify qualification on '{lbl}': {cell.note or 'provide full spec compliance confirmation.'}"
                key = (bid.bid_id, q)
                if key not in seen_q:
                    seen_q.add(key)
                    clarifications.append(
                        ClarificationRequest(
                            bid_id=bid.bid_id, question=q, related_flag="scope_gap", priority="medium"
                        )
                    )
            elif cell.state == ScopeState.not_stated:
                q = f"Confirm whether '{lbl}' is included in base bid pricing (not stated in proposal)."
                key = (bid.bid_id, q)
                if key not in seen_q:
                    seen_q.add(key)
                    clarifications.append(
                        ClarificationRequest(
                            bid_id=bid.bid_id, question=q, related_flag="scope_gap", priority="medium"
                        )
                    )
            elif cell.state == ScopeState.needs_human_review:
                reasons_s = ", ".join(cell.review_reasons) or "review needed"
                q = f"Reconcile scope classification for '{lbl}' ({reasons_s}): {cell.note or ''}".strip()
                key = (bid.bid_id, q)
                if key not in seen_q:
                    seen_q.add(key)
                    clarifications.append(
                        ClarificationRequest(
                            bid_id=bid.bid_id, question=q, related_flag="scope_gap", priority="high"
                        )
                    )

        for oq in bid.open_questions:
            key = (bid.bid_id, oq)
            if key not in seen_q:
                seen_q.add(key)
                clarifications.append(
                    ClarificationRequest(
                        bid_id=bid.bid_id, question=oq, related_flag="commercial", priority="medium"
                    )
                )

        for rf in risk_flags:
            if rf.bid_id == bid.bid_id and rf.category in ("compliance", "schedule") and rf.severity == "high":
                q = f"Address high-severity {rf.category} issue: {rf.description}"
                key = (bid.bid_id, q)
                if key not in seen_q:
                    seen_q.add(key)
                    clarifications.append(
                        ClarificationRequest(
                            bid_id=bid.bid_id, question=q, related_flag=rf.category, priority="high"
                        )
                    )

    if collapsed_generic_labels:
        clarifications.append(
            ClarificationRequest(
                bid_id="PROJECT",
                question=(
                    f"Not covered by the spec or any bid: {', '.join(collapsed_generic_labels)}; "
                    "consider adding to the spec/RFQ."
                ),
                related_flag="project_scope_note",
                priority="low",
            )
        )

    return (
        Recommendation(
            decision=decision,  # type: ignore[arg-type]
            ranked_bids=ranked_bids,
            reasons=reasons,
            conditions_to_resolve=conditions_to_resolve,
            policy_rule_fired=policy_rule_fired,
            confidence=round(rec_conf, 4),
        ),
        clarifications,
    )

