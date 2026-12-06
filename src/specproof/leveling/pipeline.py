"""End-to-end Bid Leveling pipeline combining compliance, commercial, scope, schedule, and risk."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from specproof.compliance.pipeline import run_compliance
from specproof.compliance.requirements import extract_requirements
from specproof.config import get_settings
from specproof.ingest.chunker import chunk_document
from specproof.ingest.loaders import load_document
from specproof.leveling.extract_bid import extract_bid_summary
from specproof.leveling.recommend import build_recommendation_and_clarifications
from specproof.leveling.risk import generate_risk_flags
from specproof.leveling.schedule import assess_bid_schedule
from specproof.leveling.scope_checklist import build_scope_items
from specproof.leveling.scope_matrix import classify_scope_matrix
from specproof.llm.client import LLMClient
from specproof.retrieval.hybrid import HybridRetriever
from specproof.schemas import (
    BidSummary,
    ComplianceOptions,
    ComplianceReport,
    DocumentIR,
    LevelingReport,
    ProjectContext,
    ScheduleAssessment,
)
from specproof.telemetry import RunTracer, utc_now_iso


def run_leveling(
    spec_path: str | Path,
    bid_paths: list[str | Path],
    project_context: ProjectContext,
    compliance_options: Optional[ComplianceOptions] = None,
    llm: Optional[LLMClient] = None,
    tracer: Optional[RunTracer] = None,
    allow_transformer: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> LevelingReport:
    """Level N supplier bids against one specification across compliance, scope, schedule, and risk."""
    if not bid_paths:
        raise ValueError("At least one bid document path is required for bid leveling.")

    settings = get_settings()
    run_tracer = tracer or RunTracer()
    client = llm or LLMClient(tracer=run_tracer)
    opts = compliance_options or ComplianceOptions()

    # Load and decompose spec ONCE, then share across all bids
    spec_doc = load_document(spec_path)
    requirements, skipped_paragraphs, warnings = extract_requirements(
        spec_doc,
        client,
        max_requirements=opts.max_requirements,
        tracer=run_tracer,
    )

    bid_docs: dict[str, DocumentIR] = {}
    retrievers: dict[str, HybridRetriever] = {}
    compliance_reports: dict[str, ComplianceReport] = {}
    bid_summaries: list[BidSummary] = []
    schedules: list[ScheduleAssessment] = []

    total_steps = len(bid_paths) + 2

    def _eval_one_bid(idx: int, b_path: str | Path) -> tuple[str, ComplianceReport, DocumentIR, HybridRetriever, BidSummary, ScheduleAssessment]:
        bid_id = f"B{idx}"
        if progress_cb:
            progress_cb(idx, total_steps, f"Evaluating compliance & commercial terms for {bid_id} ({Path(b_path).name})")

        comp = run_compliance(
            spec_path=spec_path,
            supplier_path=b_path,
            options=opts,
            llm=client,
            tracer=run_tracer,
            allow_transformer=allow_transformer,
            preloaded_spec_doc=spec_doc,
            preloaded_requirements=requirements,
            preloaded_skipped=skipped_paragraphs,
        )
        b_doc = load_document(b_path)
        b_chunks = chunk_document(b_doc)
        use_dense = opts.use_dense if opts.use_dense is not None else settings.use_dense
        ret = HybridRetriever(b_chunks, allow_transformer=allow_transformer, use_dense=use_dense)
        b_summary, _ = extract_bid_summary(bid_id, b_doc, b_chunks, comp, client)
        sched = assess_bid_schedule(
            b_summary,
            project_context,
            default_award_offset_days=settings.assumed_award_offset_days,
        )
        return bid_id, comp, b_doc, ret, b_summary, sched

    if opts.concurrency > 1 and len(bid_paths) > 1:
        with ThreadPoolExecutor(max_workers=min(opts.concurrency, len(bid_paths))) as pool:
            futs = [pool.submit(_eval_one_bid, idx, bp) for idx, bp in enumerate(bid_paths, start=1)]
            results = [f.result() for f in futs]
    else:
        results = [_eval_one_bid(idx, bp) for idx, bp in enumerate(bid_paths, start=1)]

    for bid_id, comp, b_doc, ret, b_summary, sched in results:
        compliance_reports[bid_id] = comp
        for w in comp.warnings:
            if w not in warnings:
                warnings.append(w)
        bid_docs[bid_id] = b_doc
        retrievers[bid_id] = ret
        bid_summaries.append(b_summary)
        schedules.append(sched)

    if progress_cb:
        progress_cb(len(bid_paths) + 1, total_steps, "Normalizing scope matrix across bids")

    scope_items = build_scope_items(requirements)
    scope_cells, matrix_warnings = classify_scope_matrix(
        scope_items=scope_items,
        bid_docs=bid_docs,
        retrievers=retrievers,
        llm=client,
        top_k=settings.retrieval_top_k,
        concurrency=opts.concurrency,
    )
    warnings.extend(matrix_warnings)

    if progress_cb:
        progress_cb(total_steps, total_steps, "Computing risk flags, ranking, and clarifications")

    risk_flags = generate_risk_flags(
        bids=bid_summaries,
        compliance_reports=compliance_reports,
        scope_cells=scope_cells,
        scope_items=scope_items,
        schedules=schedules,
    )

    recommendation, clarifications = build_recommendation_and_clarifications(
        bids=bid_summaries,
        compliance_reports=compliance_reports,
        scope_cells=scope_cells,
        scope_items=scope_items,
        schedules=schedules,
        risk_flags=risk_flags,
        ctx=project_context,
        llm=client,
    )

    return LevelingReport(
        run_id=run_tracer.run_id,
        generated_at=utc_now_iso(),
        project_context=project_context.model_dump(),
        bids=bid_summaries,
        scope_matrix=scope_cells,
        scope_items=scope_items,
        schedule=schedules,
        risk_flags=risk_flags,
        recommendation=recommendation,
        clarifications=clarifications,
        skipped_paragraphs_count=len(skipped_paragraphs),
        skipped_paragraphs=skipped_paragraphs,
        model_info=run_tracer.model_info_summary(),
        cost_latency=run_tracer.cost_latency_summary(),
        warnings=warnings,
        trace_path=str(run_tracer.trace_path),
    )

