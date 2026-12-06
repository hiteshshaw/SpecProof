"""End-to-end Spec & Submittal Compliance pipeline."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from specproof.compliance.absence import scan_document_for_absence
from specproof.compliance.calibrate import (
    apply_abstention,
    compute_calibrated_confidence,
    load_calibration_config,
)
from specproof.compliance.judge import judge_condition
from specproof.compliance.requirements import extract_requirements
from specproof.compliance.verifier import (
    extract_condition_subject,
    rollup_requirement,
    verify_and_build_condition_result,
)
from specproof.config import get_settings
from specproof.ingest.chunker import chunk_document
from specproof.ingest.loaders import load_document
from specproof.llm.client import LLMClient
from specproof.numeric.compare import evaluate_numeric_condition
from specproof.numeric.extract import extract_candidates_for_condition
from specproof.retrieval.hybrid import HybridRetriever, RetrievalResult
from specproof.schemas import (
    ComplianceOptions,
    ComplianceReport,
    ConditionResult,
    DocumentIR,
    RequirementResult,
    ReviewReason,
    SkippedParagraph,
    SpecRequirement,
    Status,
)
from specproof.telemetry import RunTracer, utc_now_iso


def run_compliance(
    spec_path: str | Path,
    supplier_path: str | Path,
    options: Optional[ComplianceOptions] = None,
    llm: Optional[LLMClient] = None,
    tracer: Optional[RunTracer] = None,
    allow_transformer: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    preloaded_spec_doc: Optional[DocumentIR] = None,
    preloaded_requirements: Optional[list[SpecRequirement]] = None,
    preloaded_skipped: Optional[list[SkippedParagraph]] = None,
) -> ComplianceReport:
    """Run full verifiable spec-vs-supplier compliance check."""
    settings = get_settings()
    opts = options or ComplianceOptions()
    run_tracer = tracer or RunTracer()
    client = llm or LLMClient(tracer=run_tracer)
    cal_cfg = load_calibration_config(settings.calibration_path)
    abstain_thr = (
        opts.abstain_threshold
        if opts.abstain_threshold is not None
        else float(cal_cfg.get("abstain_threshold", settings.abstain_threshold))
    )

    with run_tracer.step("ingest_documents", {"spec": str(spec_path), "supplier": str(supplier_path)}) as meta:
        spec_doc = preloaded_spec_doc or load_document(spec_path)
        supplier_doc = load_document(supplier_path)
        meta["outputs"] = {
            "spec_pages": len(spec_doc.pages),
            "supplier_pages": len(supplier_doc.pages),
        }

    warnings: list[str] = list(spec_doc.warnings) + list(supplier_doc.warnings)

    if preloaded_requirements is not None:
        requirements = preloaded_requirements
        skipped_paragraphs = preloaded_skipped or []
    else:
        requirements, skipped_paragraphs, req_warnings = extract_requirements(
            spec_doc,
            client,
            max_requirements=opts.max_requirements,
            tracer=run_tracer,
        )
        for w in req_warnings:
            if w not in warnings:
                warnings.append(w)

    use_dense = opts.use_dense if opts.use_dense is not None else settings.use_dense
    with run_tracer.step("index_supplier", {"supplier_doc_id": supplier_doc.doc_id, "use_dense": use_dense}) as meta:
        supplier_chunks = chunk_document(supplier_doc)
        retriever = HybridRetriever(
            supplier_chunks,
            allow_transformer=allow_transformer,
            use_dense=use_dense,
        )
        meta["outputs"] = {
            "chunks": len(supplier_chunks),
            "dense_backend": retriever.dense_backend,
        }

    if retriever.warning:
        warnings.append(retriever.warning)
        if run_tracer.stream_stderr:
            sys.stderr.write(f"[specproof:{run_tracer.run_id}] [WARN] {retriever.warning}\n")
            sys.stderr.flush()
    elif "tfidf-fallback" in retriever.dense_backend:
        warnings.append(
            "Dense embeddings unavailable offline; used TF-IDF fallback retriever."
        )

    req_results: list[RequirementResult] = []
    all_conditions: list[ConditionResult] = []
    total_reqs = len(requirements)
    absence_rejudge_llm_calls = 0

    with run_tracer.step("evaluate_conditions", {"requirements": total_reqs}) as eval_meta:
        def _eval_req(idx_req: tuple[int, SpecRequirement]) -> tuple[RequirementResult, list[ConditionResult], int]:
            idx, req = idx_req
            local_rejudge = 0
            if progress_cb:
                progress_cb(idx, total_reqs, f"Checking {req.requirement_id} ({req.spec_section})")
            if run_tracer.stream_stderr:
                sys.stderr.write(f"[specproof:{run_tracer.run_id}]   judge {req.requirement_id} ({idx}/{total_reqs}, {len(req.conditions)} cond)\n")
                sys.stderr.flush()

            cond_results: list[ConditionResult] = []
            for cond in req.conditions:
                ret = retriever.search(
                    query=cond.text,
                    attribute_hint=cond.attribute,
                    is_numeric=(cond.kind == "numeric"),
                    top_k=settings.retrieval_top_k,
                    retrieval_mode=opts.retrieval_mode,
                    required_value=cond.required_value,
                    required_unit=cond.required_unit,
                )

                num_res = None
                if cond.kind == "numeric":
                    cands = extract_candidates_for_condition(
                        ret.chunks, cond.text, attribute_hint=cond.attribute
                    )
                    num_res = evaluate_numeric_condition(
                        required_value=cond.required_value,
                        required_unit=cond.required_unit,
                        operator=cond.operator,
                        candidates=cands,
                    )

                judge_out, self_consistency, ref_map = judge_condition(
                    condition=cond,
                    retrieval=ret,
                    numeric_result=num_res,
                    llm=client,
                    enable_self_consistency=opts.enable_self_consistency,
                )

                cond_res, signals = verify_and_build_condition_result(
                    condition=cond,
                    judge_out=judge_out,
                    retrieved_chunks=ret.chunks,
                    supplier_doc=supplier_doc,
                    numeric_result=num_res,
                    llm=client,
                    enable_entailment=opts.enable_entailment_verifier,
                    quote_threshold=settings.fuzzy_quote_threshold,
                    evidence_ref_map=ref_map,
                    spec_paragraph_text=req.text,
                )
                signals["retrieval_score"] = ret.top_score
                signals["retrieval_margin"] = ret.margin
                signals["self_consistency"] = self_consistency

                cal_conf = compute_calibrated_confidence(signals, cond_res.status, cal_cfg)
                cond_res = cond_res.model_copy(update={"confidence": cal_conf})
                cond_res = apply_abstention(cond_res, abstain_thr)

                # Absence check before finalizing as `missing`
                if cond_res.status == Status.missing:
                    subj_lbl, subj_vars = extract_condition_subject(cond.text, cond.attribute)
                    scan = scan_document_for_absence(
                        cond,
                        all_chunks=supplier_chunks,
                        retrieved_chunks=ret.chunks,
                        subject_phrase=subj_lbl,
                        subject_variants=subj_vars,
                        max_hits=3,
                        supplier_doc=supplier_doc,
                    )
                    if not scan.hit_chunks:
                        cond_res = cond_res.model_copy(
                            update={
                                "absence_checked": True,
                                "absence_search_terms": scan.searched_terms,
                            }
                        )
                    else:
                        abs_ret = RetrievalResult(
                            chunks=scan.hit_chunks,
                            scores=[0.8] * len(scan.hit_chunks),
                            top_score=0.8,
                            margin=0.0,
                            query_used=f"absence_check: {' '.join(scan.searched_terms[:6])}",
                            dense_backend=retriever.dense_backend,
                        )
                        abs_num_res = None
                        if cond.kind == "numeric":
                            abs_cands = extract_candidates_for_condition(
                                abs_ret.chunks, cond.text, attribute_hint=cond.attribute
                            )
                            abs_num_res = evaluate_numeric_condition(
                                required_value=cond.required_value,
                                required_unit=cond.required_unit,
                                operator=cond.operator,
                                candidates=abs_cands,
                            )

                        calls_before = run_tracer.llm_calls
                        abs_judge, abs_sc, abs_ref_map = judge_condition(
                            condition=cond,
                            retrieval=abs_ret,
                            numeric_result=abs_num_res,
                            llm=client,
                            enable_self_consistency=opts.enable_self_consistency,
                        )
                        abs_res, abs_sig = verify_and_build_condition_result(
                            condition=cond,
                            judge_out=abs_judge,
                            retrieved_chunks=abs_ret.chunks,
                            supplier_doc=supplier_doc,
                            numeric_result=abs_num_res,
                            llm=client,
                            enable_entailment=opts.enable_entailment_verifier,
                            quote_threshold=settings.fuzzy_quote_threshold,
                            evidence_ref_map=abs_ref_map,
                            spec_paragraph_text=req.text,
                        )
                        local_rejudge += max(0, run_tracer.llm_calls - calls_before)
                        abs_sig["retrieval_score"] = abs_ret.top_score
                        abs_sig["retrieval_margin"] = abs_ret.margin
                        abs_sig["self_consistency"] = abs_sc
                        abs_conf = compute_calibrated_confidence(abs_sig, abs_res.status, cal_cfg)
                        abs_res = abs_res.model_copy(update={"confidence": abs_conf})
                        abs_res = apply_abstention(abs_res, abstain_thr)

                        if abs_res.status in (Status.complies, Status.deviates) and any(
                            sc.verified for sc in abs_res.supplier_citations
                        ):
                            cond_res = abs_res.model_copy(
                                update={
                                    "absence_checked": True,
                                    "absence_search_terms": scan.searched_terms,
                                }
                            )
                        else:
                            reasons = list(abs_res.review_reasons)
                            if ReviewReason.possible_retrieval_miss not in reasons:
                                reasons.append(ReviewReason.possible_retrieval_miss)
                            cond_res = abs_res.model_copy(
                                update={
                                    "status": Status.needs_human_review,
                                    "review_reasons": reasons,
                                    "absence_checked": True,
                                    "absence_search_terms": scan.searched_terms,
                                    "reasoning": (
                                        f"Possible retrieval miss: lexical hit(s) found outside top-5 on "
                                        f"page(s) {scan.hit_pages}, but evidence was inconclusive ({abs_res.reasoning})"
                                    ),
                                }
                            )

                cond_results.append(cond_res)
            return rollup_requirement(req, cond_results), cond_results, local_rejudge

        if opts.concurrency > 1 and total_reqs > 1:
            with ThreadPoolExecutor(max_workers=min(opts.concurrency, total_reqs)) as pool:
                eval_outs = list(pool.map(_eval_req, enumerate(requirements, start=1)))
        else:
            eval_outs = [_eval_req((idx, req)) for idx, req in enumerate(requirements, start=1)]

        for r_res, c_list, rej_n in eval_outs:
            req_results.append(r_res)
            all_conditions.extend(c_list)
            absence_rejudge_llm_calls += rej_n
        eval_meta["outputs"] = {"conditions_evaluated": len(all_conditions)}

    # Build summary stats
    req_counts = {s.value: 0 for s in Status}
    for r in req_results:
        req_counts[r.status.value] += 1

    cond_counts = {s.value: 0 for s in Status}
    cited_total = 0
    cited_verified = 0
    for c in all_conditions:
        cond_counts[c.status.value] += 1
        for sc in c.supplier_citations:
            cited_total += 1
            if sc.verified:
                cited_verified += 1

    n_conds = len(all_conditions)
    abstained = cond_counts[Status.needs_human_review.value]
    skipped_limit_count = sum(1 for sp in skipped_paragraphs if sp.reason == "max_requirements_limit")
    merged_duplicates_count = sum(len(c.duplicates) for c in all_conditions)
    summary = {
        "total_requirements": len(req_results),
        "skipped_requirements": skipped_limit_count,
        "skipped_paragraphs_count": len(skipped_paragraphs),
        "total_conditions": n_conds,
        "merged_duplicates_count": merged_duplicates_count,
        "requirement_status_counts": req_counts,
        "condition_status_counts": cond_counts,
        "abstain_threshold": abstain_thr,
        "abstain_rate": round(abstained / n_conds, 4) if n_conds else 0.0,
        "coverage": round((n_conds - abstained) / n_conds, 4) if n_conds else 0.0,
        "verified_citation_rate": round(cited_verified / cited_total, 4) if cited_total else 1.0,
        "absence_checked_count": sum(1 for c in all_conditions if c.absence_checked),
        "absence_rejudge_llm_calls": absence_rejudge_llm_calls,
    }

    return ComplianceReport(
        run_id=run_tracer.run_id,
        generated_at=utc_now_iso(),
        spec_doc_id=spec_doc.doc_id,
        supplier_doc_id=supplier_doc.doc_id,
        requirements=req_results,
        skipped_paragraphs=skipped_paragraphs,
        summary=summary,
        model_info=run_tracer.model_info_summary(),
        cost_latency=run_tracer.cost_latency_summary(),
        warnings=warnings,
        trace_path=str(run_tracer.trace_path),
    )

