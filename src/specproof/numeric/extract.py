"""Regex-first numeric and unit candidate extraction from document chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from specproof.numeric.ontology import AttributeSpec, resolve_attribute
from specproof.schemas import Chunk

_UNIT_PATTERN = (
    r"(?:kVA|MVA|kAIC|AIC|kV|VAC|VDC|V|kA|Amperes|Amps|A|Hz|"
    r"mm|cm|inches|inch|in|ft|kg|lbs|lb|"
    r"weeks|week|wks|days|day|months|month|mos|years|year|yrs|"
    r"degC|°C|degF|°F|%)"
)

_RANGE_RE = re.compile(
    rf"(?P<lo>\d[\d,]*(?:\.\d+)?)\s*(?:-|–|to)\s*(?P<hi>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>{_UNIT_PATTERN})\b",
    re.IGNORECASE,
)

_SINGLE_RE = re.compile(
    rf"(?P<qual>(?:up\s+to|min(?:imum)?\.?|max(?:imum)?\.?|not\s+less\s+than|at\s+least|<=|>=|<|>)\s*)?"
    rf"(?P<val>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>{_UNIT_PATTERN})(?=\b|\s|[,;.)\]])",
    re.IGNORECASE,
)


@dataclass
class NumericCandidate:
    """A numeric measurement extracted from a specific chunk."""

    value: float
    high_value: Optional[float]
    unit: str
    is_range: bool
    qualifier: str
    raw_match: str
    context: str
    chunk_id: str
    page: int
    relevance_score: float


def _parse_num(s: str) -> float:
    return float(s.replace(",", ""))


def _canonicalize_unit_token(unit: str) -> str:
    u = unit.strip()
    mapping = {
        "amps": "A",
        "amp": "A",
        "amperes": "A",
        "vac": "V",
        "vdc": "V",
        "kaic": "kA",
        "aic": "A",
        "wks": "week",
        "weeks": "week",
        "week": "week",
        "days": "day",
        "day": "day",
        "mos": "month",
        "months": "month",
        "month": "month",
        "yrs": "year",
        "years": "year",
        "year": "year",
        "inches": "inch",
        "inch": "inch",
        "in": "inch",
        "lbs": "lb",
        "°c": "degC",
        "°f": "degF",
    }
    return mapping.get(u.lower(), u)


def _unit_compatible(unit_canon: str, spec: Optional[AttributeSpec]) -> bool:
    if spec is None or not spec.compatible_units:
        return True
    canon_allowed = {_canonicalize_unit_token(u).lower() for u in spec.compatible_units}
    return unit_canon.lower() in canon_allowed


def extract_candidates_from_text(
    text: str,
    chunk_id: str,
    page: int,
    attribute_spec: Optional[AttributeSpec] = None,
) -> list[NumericCandidate]:
    """Extract numeric (value, unit) candidates from text, scoring proximity to attribute synonyms."""
    candidates: list[NumericCandidate] = []
    occupied_spans: list[tuple[int, int]] = []

    synonyms_lower = [s.lower() for s in attribute_spec.synonyms] if attribute_spec else []
    text_lower = text.lower()

    def score_context(start: int, end: int) -> float:
        if not synonyms_lower:
            return 0.5
        win_start = max(0, start - 90)
        win_end = min(len(text), end + 90)
        window = text_lower[win_start:win_end]
        best = 0.0
        for syn in synonyms_lower:
            idx = window.find(syn)
            if idx != -1:
                dist = abs((win_start + idx) - start)
                score = max(0.2, 1.0 - (dist / 120.0))
                if score > best:
                    best = score
        return best

    for m in _RANGE_RE.finditer(text):
        lo = _parse_num(m.group("lo"))
        hi = _parse_num(m.group("hi"))
        unit = _canonicalize_unit_token(m.group("unit"))
        if not _unit_compatible(unit, attribute_spec):
            continue
        occupied_spans.append((m.start(), m.end()))
        ctx = text[max(0, m.start() - 40) : min(len(text), m.end() + 40)].strip()
        candidates.append(
            NumericCandidate(
                value=lo,
                high_value=hi,
                unit=unit,
                is_range=True,
                qualifier="",
                raw_match=m.group(0),
                context=ctx,
                chunk_id=chunk_id,
                page=page,
                relevance_score=score_context(m.start(), m.end()),
            )
        )

    for m in _SINGLE_RE.finditer(text):
        if any(s <= m.start() < e for s, e in occupied_spans):
            continue
        val = _parse_num(m.group("val"))
        unit = _canonicalize_unit_token(m.group("unit"))
        if not _unit_compatible(unit, attribute_spec):
            continue
        qual = (m.group("qual") or "").strip().lower()
        ctx = text[max(0, m.start() - 40) : min(len(text), m.end() + 40)].strip()
        candidates.append(
            NumericCandidate(
                value=val,
                high_value=None,
                unit=unit,
                is_range=False,
                qualifier=qual,
                raw_match=m.group(0),
                context=ctx,
                chunk_id=chunk_id,
                page=page,
                relevance_score=score_context(m.start(), m.end()),
            )
        )

    return candidates


def extract_candidates_for_condition(
    chunks: list[Chunk],
    condition_text: str,
    attribute_hint: Optional[str] = None,
) -> list[NumericCandidate]:
    """Extract and rank numeric candidates across retrieved chunks for one condition."""
    spec = resolve_attribute(condition_text, attribute_hint)
    all_cands: list[NumericCandidate] = []
    for ch in chunks:
        cands = extract_candidates_from_text(
            ch.text,
            chunk_id=ch.chunk_id,
            page=ch.page,
            attribute_spec=spec,
        )
        all_cands.extend(cands)
    # Keep only candidates with synonym context match if an attribute spec was matched,
    # unless none had context matches.
    if spec is not None:
        contextual = [c for c in all_cands if c.relevance_score > 0.0]
        if contextual:
            all_cands = contextual
    all_cands.sort(key=lambda c: c.relevance_score, reverse=True)
    return all_cands

