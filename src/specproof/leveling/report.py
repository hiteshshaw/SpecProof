"""Report exporters for ComplianceReport and LevelingReport (JSON, Markdown, CSV)."""

from __future__ import annotations

import csv
from pathlib import Path

from specproof.schemas import ComplianceReport, LevelingReport


def write_compliance_outputs(report: ComplianceReport, out_dir: str | Path) -> dict[str, Path]:
    """Write compliance_report.json and compliance_report.md to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "compliance_report.json"
    md_path = out / "compliance_report.md"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    s = report.summary
    counts = s.get("condition_status_counts", {})
    lines = [
        f"# SpecProof Compliance Report (`{report.run_id}`)",
        "",
        f"- **Generated:** {report.generated_at}",
        f"- **Spec Doc ID:** `{report.spec_doc_id}`",
        f"- **Supplier Doc ID:** `{report.supplier_doc_id}`",
        f"- **Requirements Checked:** {s.get('total_requirements', 0)} "
        f"(Conditions: {s.get('total_conditions', 0)}, Merged Duplicates: {s.get('merged_duplicates_count', 0)}, "
        f"Skipped Paragraphs: {s.get('skipped_paragraphs_count', 0)})",
        f"- **Condition Statuses:** `complies={counts.get('complies', 0)}`, "
        f"`deviates={counts.get('deviates', 0)}`, `missing={counts.get('missing', 0)}`, "
        f"`needs_human_review={counts.get('needs_human_review', 0)}`",
        f"- **Coverage:** {s.get('coverage', 0):.1%} | **Abstain Rate:** {s.get('abstain_rate', 0):.1%} | "
        f"**Verified Citation Rate:** {s.get('verified_citation_rate', 1.0):.1%}",
        f"- **Model:** `{report.model_info.get('primary_model')}` ({report.model_info.get('primary_provider')}) | "
        f"**Wall Time:** {report.cost_latency.get('wall_seconds')}s | "
        f"**Paid-Equiv Est.:** ${report.cost_latency.get('paid_equivalent_estimate_usd', 0):.5f} (Actual: $0.00)",
        "",
    ]
    per_prov = report.cost_latency.get("per_provider", {})
    if per_prov:
        lines.append("## Provider Call Breakdown")
        for p, v in per_prov.items():
            lines.append(
                f"- **{p}** ({', '.join(v.get('models', []))}): "
                f"{v.get('calls', 0)} ok, {v.get('failures', 0)} failed, "
                f"{v.get('total_tokens', 0)} tokens, {v.get('seconds', 0)}s"
            )
        lines.append("")

    if report.warnings:
        lines.append("## Warnings")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## Requirements & Atomic Conditions")
    lines.append("")
    lines.append("| Req | Section | Status | Strength | Conf | Condition | Spec Cite | Supplier Cite | Reasoning |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for req in report.requirements:
        for cond in req.conditions:
            sc = f"p.{cond.spec_citation.page}"
            sup_c = (
                ", ".join(f"p.{c.page} ({c.match_ratio:.2f})" for c in cond.supplier_citations)
                if cond.supplier_citations
                else "—"
            )
            reason_clean = cond.reasoning.replace("|", "/").replace("\n", " ")
            if cond.absence_checked:
                terms_s = ", ".join(cond.absence_search_terms[:6])
                reason_clean += f" [absence_checked=true; searched: {terms_s}]"
            text_clean = cond.text.replace("|", "/").replace("\n", " ")[:120]
            strength = cond.evidence_strength or "—"
            lines.append(
                f"| {req.requirement_id} | {req.spec_section or ''} | **{cond.status.value}** | "
                f"{strength} | {cond.confidence:.2f} | {text_clean} | {sc} | {sup_c} | {reason_clean} |"
            )

    if report.skipped_paragraphs:
        lines.extend(["", "## Skipped Paragraphs (No Silent Drops)", ""])
        lines.append("| ID | Page | Section | Reason | Snippet |")
        lines.append("|---|---|---|---|---|")
        for sp in report.skipped_paragraphs:
            snip = sp.text_snippet.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {sp.paragraph_id} | p.{sp.page} | {sp.spec_section or ''} | `{sp.reason}` | {snip} |"
            )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def write_leveling_outputs(report: LevelingReport, out_dir: str | Path) -> dict[str, Path]:
    """Write report.json, report.md, and scope_matrix.csv to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    csv_path = out / "scope_matrix.csv"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # Scope Matrix CSV
    bid_ids = [b.bid_id for b in report.bids]
    cell_lookup = {(c.scope_item_id, c.bid_id): c for c in report.scope_matrix}

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scope_item_id", "label", "source"] + bid_ids)
        for item in report.scope_items:
            row = [item["id"], item["label"], item["source"]]
            for bid_id in bid_ids:
                cell = cell_lookup.get((item["id"], bid_id))
                if cell:
                    pg = f" (p.{cell.citations[0].page})" if cell.citations else ""
                    row.append(f"{cell.state.value}{pg}")
                else:
                    row.append("not_stated")
            writer.writerow(row)

    # Markdown Report
    allowances_cfg = report.project_context.get("allowances") or {}
    allowances_str = (
        ", ".join(f"`{k}`=${v:,.2f}" for k, v in allowances_cfg.items())
        if allowances_cfg
        else "None"
    )
    awd_cfg = report.project_context.get("assumed_award_date")
    awd_label = f"{awd_cfg} (caller-provided)" if awd_cfg else "auto-default (today + 14 days)"
    app_cfg = report.project_context.get("approval_duration_days")
    app_label = f"{app_cfg} days (caller-provided)" if app_cfg is not None else "not provided"

    max_share_cfg = report.project_context.get("max_review_share_for_award")
    max_share_label = f"{float(max_share_cfg):.0%} (config/caller)" if max_share_cfg is not None else "25% (default)"

    lines = [
        f"# SpecProof Bid Leveling Report (`{report.run_id}`)",
        "",
        f"- **Generated:** {report.generated_at}",
        f"- **Need-By Date:** {report.project_context.get('need_by_date')}",
        f"- **Assumed Award Date:** {awd_label}",
        f"- **Approval Duration (Submittals):** {app_label}",
        f"- **Caller-Provided Allowances:** {allowances_str}",
        f"- **Max Review Share for Award:** {max_share_label}",
        f"- **Spec Skipped Paragraphs:** {report.skipped_paragraphs_count}",
        f"- **Decision:** `{report.recommendation.decision}` (confidence {report.recommendation.confidence:.2f})",
        f"- **Policy Rule Fired:** {report.recommendation.policy_rule_fired or '—'}",
        f"- **Model:** `{report.model_info.get('primary_model')}` | "
        f"**Wall Time:** {report.cost_latency.get('wall_seconds')}s | "
        f"**HTTP 429s:** {report.cost_latency.get('http_429_count', 0)} | "
        f"**Paid-Equiv Est.:** ${report.cost_latency.get('paid_equivalent_estimate_usd', 0):.5f} (Actual: $0.00)",
        "",
    ]
    per_prov = report.cost_latency.get("per_provider", {})
    if per_prov:
        lines.append("## Provider Call Breakdown")
        for p, v in per_prov.items():
            lines.append(
                f"- **{p}** ({', '.join(v.get('models', []))}): "
                f"{v.get('calls', 0)} ok, {v.get('failures', 0)} failed, "
                f"{v.get('total_tokens', 0)} tokens, {v.get('seconds', 0)}s"
            )
        lines.append("")
    lines.append("## Recommendation")
    if report.recommendation.policy_rule_fired:
        lines.append(f"- **Policy Rule:** {report.recommendation.policy_rule_fired}")
    for r in report.recommendation.reasons:
        lines.append(f"- {r}")
    if report.recommendation.conditions_to_resolve:
        lines.append("")
        lines.append("### Conditions / Blockers to Resolve")
        for c in report.recommendation.conditions_to_resolve:
            lines.append(f"- {c}")

    def _fmt_cites(cites) -> str:
        verified = [c for c in cites if c.verified]
        if verified:
            return "; ".join(
                f"p.{c.page}: \"{c.quote.replace('|', '/').replace(chr(10), ' ')}\""
                for c in verified
            )
        return ""

    lines.extend(["", "## Ranked Bids & Commercial Summary", ""])
    lines.append(
        "| Rank | Bid | Vendor | Base Price | Adjusted Price | Price Arithmetic | Price Citation | Lead Time | Compliance (C/D/M/R) | Blockers |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    bid_map = {b.bid_id: b for b in report.bids}
    for rb in report.recommendation.ranked_bids:
        b = bid_map[rb["bid_id"]]
        cs = b.compliance_summary
        comp_str = f"{cs.get('complies',0)}/{cs.get('deviates',0)}/{cs.get('missing',0)}/{cs.get('needs_human_review',0)}"
        has_verif_price = b.base_price is not None and any(c.verified for c in b.price_citations)
        base_s = (
            f"${b.base_price:,.0f}" + ("" if has_verif_price else " [unverified]")
            if b.base_price is not None
            else "—"
        )
        adj_s = (
            f"${rb['adjusted_price']:,.0f}" + ("" if has_verif_price else " [unverified]")
            if rb.get("adjusted_price") is not None
            else "—"
        )
        arith_s = str(rb.get("price_arithmetic") or "—")
        if rb.get("unquantified_gaps"):
            arith_s += f" (unquantified gap: {', '.join(rb['unquantified_gaps'])})"
        arith_s = arith_s.replace("|", "/")
        p_cite_s = _fmt_cites(b.price_citations) or ("[unverified]" if b.base_price is not None else "—")
        has_verif_lt = b.lead_time_weeks is not None and any(c.verified for c in b.lead_time_citations)
        lt_s = (
            f"{b.lead_time_weeks:g}w ({b.lead_time_basis})" + ("" if has_verif_lt else " [unverified]")
            if b.lead_time_weeks is not None
            else "—"
        )
        blk_s = "; ".join(rb.get("blocking_issues", [])) or "None"
        lines.append(
            f"| {rb['rank']} | {b.bid_id} | {b.vendor_name or '—'} | {base_s} | {adj_s} | {arith_s} | {p_cite_s} | {lt_s} | {comp_str} | {blk_s} |"
        )

    lines.extend(["", "## Schedule Assessment", ""])
    lines.append("| Bid | Assumed Award | Est. Delivery | Float (Days) | Risk | Lead-Time Citation | Assumptions |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in report.schedule:
        b = bid_map.get(s.bid_id)
        lt_cite_s = _fmt_cites(s.citations)
        if not lt_cite_s:
            lt_cite_s = "[unverified]" if (b and b.lead_time_weeks is not None) else "—"
        assump_s = "; ".join(s.assumptions).replace("|", "/")
        lines.append(
            f"| {s.bid_id} | {s.assumed_award_date} | {s.estimated_delivery_date or 'unknown'} | "
            f"{s.float_days if s.float_days is not None else '—'} | **{s.risk}** | {lt_cite_s} | {assump_s} |"
        )

    lines.extend(["", "## Scope Matrix", ""])
    lines.append("| Scope Item | Source | " + " | ".join(bid_ids) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(bid_ids)) + "|")
    for item in report.scope_items:
        row_cells = []
        for bid_id in bid_ids:
            cell = cell_lookup.get((item["id"], bid_id))
            if cell:
                pg = f" (p.{cell.citations[0].page})" if cell.citations else ""
                rs = f" [{', '.join(cell.review_reasons)}]" if cell.review_reasons else ""
                row_cells.append(f"`{cell.state.value}`{pg}{rs}")
            else:
                row_cells.append("`not_stated`")
        lines.append(f"| {item['label']} | {item['source']} | " + " | ".join(row_cells) + " |")

    if report.risk_flags:
        lines.extend(["", "## Risk Flags", ""])
        for rf in report.risk_flags:
            cites = ", ".join(f"{c.doc_name} p.{c.page}" for c in rf.citations) if rf.citations else "computed/missing"
            lines.append(f"- **[{rf.severity.upper()}] {rf.bid_id} ({rf.category}):** {rf.description} *(Source: {cites})*")

    if report.clarifications:
        lines.extend(["", f"## Supplier Clarification Questions ({len(report.clarifications)})", ""])
        for cl in report.clarifications:
            prio = f" [{cl.priority.upper()}]" if cl.priority else ""
            lines.append(f"- **{cl.bid_id}**{prio}: {cl.question}")

    if report.skipped_paragraphs:
        lines.extend(["", "## Spec Skipped Paragraphs (No Silent Drops)", ""])
        lines.append("| ID | Page | Section | Reason | Snippet |")
        lines.append("|---|---|---|---|---|")
        for sp in report.skipped_paragraphs:
            snip = sp.text_snippet.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {sp.paragraph_id} | p.{sp.page} | {sp.spec_section or ''} | `{sp.reason}` | {snip} |"
            )

    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        for w in report.warnings:
            lines.append(f"- {w}")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "csv": csv_path}

