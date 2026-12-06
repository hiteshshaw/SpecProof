"""Compliance judge: evaluates one atomic condition using numbered evidence references."""

from __future__ import annotations

import json
import re
from typing import Optional

from specproof.ingest.loaders import normalize_text
from specproof.llm.client import LLMClient, LLMError
from specproof.numeric.compare import NumericComparisonResult
from specproof.retrieval.hybrid import RetrievalResult
from specproof.schemas import AtomicCondition, Chunk, JudgeLLMOutput, Status

_MD_SEP_RE = re.compile(r"^\|\s*[-:|\s]+\|$")


def split_chunk_into_evidence_units(chunk: Chunk) -> list[str]:
    """Split a chunk into numbered sentence or table-row lines for quote-by-reference."""
    if chunk.is_table:
        units: list[str] = []
        for raw_line in chunk.raw_text.splitlines():
            s = raw_line.strip()
            if not s or _MD_SEP_RE.match(s):
                continue
            norm = normalize_text(s)
            if norm:
                units.append(norm)
        return units or [normalize_text(chunk.raw_text)]

    units = []
    for raw_line in chunk.raw_text.splitlines():
        line = normalize_text(raw_line)
        if not line:
            continue
        # Split sentences while avoiding splits inside decimal numbers (e.g. 13.8)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\(])", line)
        for p in parts:
            p_clean = p.strip()
            if p_clean:
                units.append(p_clean)
    return units or ([chunk.text] if chunk.text else [])


def format_chunks_with_evidence_refs(
    retrieval: RetrievalResult,
) -> tuple[str, dict[str, tuple[Chunk, str]]]:
    """Format retrieved chunks with [E1], [E2], ... line IDs and return ref_map."""
    if not retrieval.chunks:
        return "(No chunks available in supplier document.)", {}

    parts: list[str] = []
    ref_map: dict[str, tuple[Chunk, str]] = {}
    seq = 0

    for ch, score in zip(retrieval.chunks, retrieval.scores):
        kind_lbl = "TABLE" if ch.is_table else "TEXT"
        sec = f" | {ch.section_path}" if ch.section_path else ""
        header = f"[{ch.chunk_id} | Page {ch.page} | {kind_lbl}{sec} | score={score:.3f}]"
        lines = [header]
        for unit in split_chunk_into_evidence_units(ch):
            seq += 1
            eid = f"E{seq}"
            ref_map[eid] = (ch, unit)
            lines.append(f"[{eid}] {unit}")
        parts.append("\n".join(lines))

    return "\n\n---\n\n".join(parts), ref_map


def format_chunks_for_prompt(retrieval: RetrievalResult) -> str:
    """Backward-compatible helper returning numbered evidence text."""
    txt, _ = format_chunks_with_evidence_refs(retrieval)
    return txt


def judge_condition(
    condition: AtomicCondition,
    retrieval: RetrievalResult,
    numeric_result: Optional[NumericComparisonResult],
    llm: LLMClient,
    enable_self_consistency: bool = True,
) -> tuple[JudgeLLMOutput, Optional[int], dict[str, tuple[Chunk, str]]]:
    """Invoke the compliance judge for one condition, returning output, SC flag, and ref_map."""
    cond_payload = {
        "condition_id": condition.condition_id,
        "text": condition.text,
        "kind": condition.kind,
        "mandatory": condition.mandatory,
        "attribute": condition.attribute,
        "operator": condition.operator,
        "required_value": condition.required_value,
        "required_unit": condition.required_unit,
    }
    num_payload = (
        {
            "result": numeric_result.result,
            "details": numeric_result.details,
            "arithmetic": numeric_result.arithmetic,
            "found_value": numeric_result.found_value,
            "found_unit": numeric_result.found_unit,
            "conflicting": numeric_result.conflicting,
        }
        if numeric_result is not None
        else None
    )

    formatted_chunks, ref_map = format_chunks_with_evidence_refs(retrieval)
    variables = {
        "condition_json": json.dumps(cond_payload, indent=2),
        "numeric_result_json": json.dumps(num_payload, indent=2) if num_payload else "null",
        "chunks_with_ids_and_pages": formatted_chunks,
    }

    try:
        out = llm.chat_json("judge", variables, JudgeLLMOutput, max_tokens=512, temperature=0.0)
    except LLMError as exc:
        return (
            JudgeLLMOutput(
                status=Status.needs_human_review,
                supporting_chunk_ids=[],
                evidence_ids=[],
                quote="",
                reasoning=f"LLM evaluation unavailable ({exc}); flagged for human review.",
                self_confidence=0.0,
                review_reason="provider_error",
            ),
            None,
            ref_map,
        )

    self_consistency: Optional[int] = None
    numeric_disagrees = (
        numeric_result is not None
        and numeric_result.result in ("satisfied", "violated")
        and (
            (numeric_result.result == "satisfied" and out.status != Status.complies)
            or (numeric_result.result == "violated" and out.status != Status.deviates)
        )
    )
    borderline = out.status in (Status.complies, Status.deviates) and out.self_confidence < 0.72

    if enable_self_consistency and (numeric_disagrees or borderline):
        try:
            out2 = llm.chat_json("judge", variables, JudgeLLMOutput, max_tokens=512, temperature=0.2)
            self_consistency = 1 if out2.status == out.status else 0
            if self_consistency == 0:
                out.status = Status.needs_human_review
                out.review_reason = "conflicting_evidence"
                out.reasoning = (
                    f"Self-consistency check disagreed ({out.status.value} vs {out2.status.value}); "
                    f"handed off for review."
                )
        except LLMError:
            self_consistency = None

    return out, self_consistency, ref_map
