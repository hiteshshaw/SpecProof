"""Specification requirement decomposition into verified atomic conditions."""

from __future__ import annotations

import json
import re
import sys
from contextlib import nullcontext
from typing import Optional

from rapidfuzz import fuzz

from specproof.config import get_settings
from specproof.ingest.loaders import normalize_text
from specproof.ingest.spec_parser import parse_spec
from specproof.llm.client import LLMClient, LLMError
from specproof.numeric.ontology import resolve_attribute
from specproof.schemas import (
    AtomicCondition,
    Citation,
    ConditionListDraft,
    DocumentIR,
    SkippedParagraph,
    SpecParagraph,
    SpecRequirement,
)
from specproof.telemetry import RunTracer


def _paragraph_priority(p: SpecParagraph) -> tuple[int, int]:
    """Sort key prioritizing PART 2 PRODUCTS and submittal/testing sections."""
    sec = (p.section_path or "").upper()
    if "PART 2" in sec:
        tier = 0
    elif "SUBMITTAL" in sec or "TEST" in sec or "WARRANTY" in sec or "COMMISSION" in sec:
        tier = 1
    elif "PART 3" in sec:
        tier = 2
    else:
        tier = 3
    return (tier, p.page)


def _verify_source_span(span: str, paragraph_text: str) -> tuple[bool, float]:
    norm_span = normalize_text(span)
    norm_para = normalize_text(paragraph_text)
    if not norm_span:
        return False, 0.0
    if norm_span.lower() in norm_para.lower():
        return True, 1.0
    ratio = fuzz.partial_ratio(norm_span.lower(), norm_para.lower()) / 100.0
    return ratio >= 0.85, round(ratio, 4)


def _make_spec_citation(doc: DocumentIR, page_num: int, quote: str) -> Citation:
    page = next((p for p in doc.pages if p.page_number == page_num), None)
    norm_q = normalize_text(quote)
    if page is None or not norm_q:
        return Citation(
            doc_id=doc.doc_id,
            doc_name=doc.doc_name,
            page=max(1, page_num),
            quote=norm_q or quote,
            verified=False,
            match_ratio=0.0,
        )
    if norm_q.lower() in page.normalized_text.lower():
        return Citation(
            doc_id=doc.doc_id,
            doc_name=doc.doc_name,
            page=page_num,
            quote=norm_q,
            verified=True,
            match_ratio=1.0,
        )
    ratio = fuzz.partial_ratio(norm_q.lower(), page.normalized_text.lower()) / 100.0
    return Citation(
        doc_id=doc.doc_id,
        doc_name=doc.doc_name,
        page=page_num,
        quote=norm_q,
        verified=ratio >= 0.90,
        match_ratio=round(ratio, 4),
    )


def _to_skipped(p: SpecParagraph, reason: str) -> SkippedParagraph:
    return SkippedParagraph(
        paragraph_id=p.paragraph_id,
        spec_section=p.section_path,
        page=p.page,
        text_snippet=p.text[:160],
        reason=reason,
    )


def extract_requirements(
    doc: DocumentIR,
    llm: LLMClient,
    max_requirements: Optional[int] = None,
    tracer: Optional[RunTracer] = None,
    reuse_spec_cache: bool = True,
) -> tuple[list[SpecRequirement], list[SkippedParagraph], list[str]]:
    """Parse spec paragraphs and decompose substantive requirements into atomic conditions."""
    settings = get_settings()
    limit = max_requirements if max_requirements is not None else settings.max_requirements

    spec_cache_file = settings.cache_dir / "specs" / f"{doc.doc_id}_reqs_v3_m{limit}.json"
    if reuse_spec_cache and spec_cache_file.exists():
        try:
            payload = json.loads(spec_cache_file.read_text(encoding="utf-8"))
            reqs = [SpecRequirement.model_validate(r) for r in payload["requirements"]]
            skipped_list = [SkippedParagraph.model_validate(s) for s in payload.get("skipped_paragraphs", [])]
            if tracer:
                tracer.log_step(
                    step="extract_requirements:cache_hit",
                    inputs={"doc_id": doc.doc_id, "limit": limit},
                    outputs={"requirements": len(reqs), "skipped_paragraphs": len(skipped_list)},
                )
            return reqs, skipped_list, list(payload.get("warnings", []))
        except Exception:
            pass

    ctx_mgr = tracer.step("extract_requirements", {"doc_id": doc.doc_id, "limit": limit}) if tracer else nullcontext({})
    with ctx_mgr as step_meta:
        paragraphs, warnings = parse_spec(doc)
        skipped_paragraphs: list[SkippedParagraph] = []
        substantive: list[SpecParagraph] = []

        for p in paragraphs:
            if p.is_reference_list:
                skipped_paragraphs.append(_to_skipped(p, "reference_list"))
                continue
            is_substantive = p.modality in ("shall", "should", "may") or bool(
                re.search(r"\b(?:submit|warranty|testing|training|spares)\b", p.text, re.I)
            )
            if not is_substantive:
                skipped_paragraphs.append(_to_skipped(p, "informational"))
                continue
            substantive.append(p)

        substantive.sort(key=_paragraph_priority)
        if len(substantive) > limit:
            overflow = substantive[limit:]
            substantive = substantive[:limit]
            for ov in overflow:
                skipped_paragraphs.append(_to_skipped(ov, "max_requirements_limit"))
            warnings.append(
                f"Spec requirement count exceeded MAX_REQUIREMENTS={limit}; "
                f"skipped {len(overflow)} lower-priority paragraph(s) (Part 1/general)."
            )

        requirements: list[SpecRequirement] = []
        cond_seq = 0
        kept_conds = 0
        merged_duplicates_count = 0
        seen_by_text: dict[str, AtomicCondition] = {}
        seen_by_span: dict[str, AtomicCondition] = {}
        total_sub = len(substantive)
        had_llm_fallback = False

        def _dedupe_norm(val: str) -> str:
            return re.sub(r"\s+", " ", normalize_text(val)).strip().lower().rstrip(".;,")

        for req_idx, para in enumerate(substantive, start=1):
            req_id = f"R-{req_idx:03d}"
            if tracer and tracer.stream_stderr:
                sys.stderr.write(f"[specproof:{tracer.run_id}]   decompose {req_id} ({req_idx}/{total_sub}, {para.section_path})\n")
                sys.stderr.flush()
            drafts = []
            try:
                res = llm.chat_json(
                    "requirement_decomposition",
                    {
                        "section_path": para.section_path,
                        "page": para.page,
                        "text": para.text,
                    },
                    ConditionListDraft,
                    max_tokens=1024,
                )
                drafts = res.conditions
            except LLMError as exc:
                had_llm_fallback = True
                warnings.append(f"Requirement {req_id} decomposition fell back to single condition ({exc}).")
                drafts = []

            atomic_conditions: list[AtomicCondition] = []
            had_duplicate_merge = False
            for d in drafts:
                ok_span, _ = _verify_source_span(d.source_span, para.text)
                if not ok_span:
                    continue
                cond_seq += 1
                cand_id = f"C-{cond_seq:04d}"
                clean_text = d.text.strip()
                text_key = _dedupe_norm(clean_text)
                span_key = _dedupe_norm(d.source_span) if d.source_span else ""
                dup_target = seen_by_text.get(text_key) or (
                    seen_by_span.get(span_key) if span_key else None
                )
                if dup_target is not None:
                    dup_target.duplicates.append(cand_id)
                    merged_duplicates_count += 1
                    had_duplicate_merge = True
                    continue

                mandatory_flag = bool(d.mandatory and para.modality == "shall")
                attr = d.attribute
                if d.kind == "numeric" and not attr:
                    spec_attr = resolve_attribute(d.text)
                    attr = spec_attr.name if spec_attr else None
                new_cond = AtomicCondition(
                    condition_id=cand_id,
                    requirement_id=req_id,
                    spec_section=para.section_path,
                    text=clean_text,
                    kind=d.kind,
                    mandatory=mandatory_flag,
                    attribute=attr,
                    operator=d.operator,
                    required_value=d.required_value,
                    required_unit=d.required_unit,
                    spec_citation=_make_spec_citation(doc, para.page, d.source_span or para.text),
                    has_unresolved_placeholder=para.has_unresolved_placeholder,
                    duplicates=[],
                )
                seen_by_text[text_key] = new_cond
                if span_key:
                    seen_by_span[span_key] = new_cond
                atomic_conditions.append(new_cond)
                kept_conds += 1

            if not atomic_conditions and para.modality in ("shall", "should") and not drafts:
                # Only fallback when LLM errored or returned nothing on an explicit shall/should sentence
                # (Wait: if LLM explicitly returned [] on a heading like "1.2 SUBMITTALS", record zero_conditions!)
                if had_llm_fallback:
                    cond_seq += 1
                    spec_attr = resolve_attribute(para.text)
                    fb_cond = AtomicCondition(
                        condition_id=f"C-{cond_seq:04d}",
                        requirement_id=req_id,
                        spec_section=para.section_path,
                        text=para.text,
                        kind="numeric" if spec_attr else "text",
                        mandatory=(para.modality == "shall"),
                        attribute=spec_attr.name if spec_attr else None,
                        spec_citation=_make_spec_citation(doc, para.page, para.text[:200]),
                        has_unresolved_placeholder=para.has_unresolved_placeholder,
                    )
                    atomic_conditions.append(fb_cond)
                    kept_conds += 1

            if atomic_conditions:
                requirements.append(
                    SpecRequirement(
                        requirement_id=req_id,
                        spec_section=para.section_path,
                        page=para.page,
                        text=para.text,
                        mandatory=(para.modality == "shall"),
                        has_unresolved_placeholder=para.has_unresolved_placeholder,
                        conditions=atomic_conditions,
                    )
                )
            else:
                skip_reason = "duplicate_conditions" if had_duplicate_merge else "zero_conditions"
                skipped_paragraphs.append(_to_skipped(para, skip_reason))

        if merged_duplicates_count:
            warnings.append(f"Merged {merged_duplicates_count} duplicate condition(s) across spec.")

        if skipped_paragraphs:
            reason_counts: dict[str, int] = {}
            for sp in skipped_paragraphs:
                reason_counts[sp.reason] = reason_counts.get(sp.reason, 0) + 1
            warnings.append(
                f"Skipped {len(skipped_paragraphs)} spec paragraph(s) ({reason_counts}); recorded in skipped_paragraphs."
            )

        if isinstance(step_meta, dict):
            step_meta["outputs"] = {
                "requirements": len(requirements),
                "conditions": kept_conds,
                "merged_duplicates": merged_duplicates_count,
                "skipped_paragraphs": len(skipped_paragraphs),
            }

    if reuse_spec_cache and requirements and not had_llm_fallback:
        spec_cache_file.parent.mkdir(parents=True, exist_ok=True)
        spec_cache_file.write_text(
            json.dumps(
                {
                    "requirements": [r.model_dump() for r in requirements],
                    "skipped_paragraphs": [s.model_dump() for s in skipped_paragraphs],
                    "warnings": warnings,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return requirements, skipped_paragraphs, warnings
