"""Deterministic citation verifier, numeric cross-checker, entailment check, and roll-up."""

from __future__ import annotations

import re
from typing import Literal, Optional

from rapidfuzz import fuzz

from specproof.ingest.loaders import normalize_text
from specproof.llm.client import LLMClient, LLMError
from specproof.numeric.compare import NumericComparisonResult
from specproof.schemas import (
    AtomicCondition,
    Chunk,
    Citation,
    ConditionResult,
    DocumentIR,
    EntailmentLLMOutput,
    JudgeLLMOutput,
    PageIR,
    RequirementResult,
    ReviewReason,
    SpecRequirement,
    Status,
)


_NUM_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?")

_BRAND_CUE_RE = re.compile(
    r"(?:\bbasis\s+of\s+design\b|\bor\s+(?:approved\s+)?equal\b|\bor\s+equivalent\b|"
    r"\bno\s+substitutions?\b|\bno\s+equals?\b|\bsole\s+source\b|"
    r"\b(?:S&C|Vista|Eaton|VacClad|Square\s*D|Schneider|Masterclad|Siemens|ABB|"
    r"Cutler-Hammer|Powell|G&W)\b)",
    re.IGNORECASE,
)
_NO_SUB_RE = re.compile(
    r"\b(?:no\s+substitutions?|no\s+equals?|sole\s+source|"
    r"substitutions?\s+(?:are\s+)?(?:not\s+permitted|prohibited|not\s+allowed))\b",
    re.IGNORECASE,
)


def detect_brand_named_condition(
    condition_text: str,
    spec_context_text: Optional[str] = None,
) -> tuple[bool, str]:
    """Detect basis-of-design brand-named condition and whether substitutions are forbidden or allowed/silent."""
    combined = f"{condition_text} {spec_context_text or ''}".strip()
    is_brand = bool(_BRAND_CUE_RE.search(condition_text)) or bool(
        re.search(r"\bbasis\s+of\s+design\b", spec_context_text or "", re.IGNORECASE)
    )
    if not is_brand:
        return False, "none"
    if _NO_SUB_RE.search(combined):
        return True, "forbidden"
    return True, "allowed_or_silent"


_SUBJECT_SYNONYMS: dict[str, list[str]] = {
    "ground bus": ["ground bus", "grounding bus", "earth bus", "ground buses"],
    "main bus": ["main bus", "primary bus", "main busbar", "primary busbar", "busbar", "busbars", "all buses", "main buses"],
    "enclosure": ["enclosure", "enclosures", "cabinet", "cabinets", "housing", "housings"],
    "circuit breaker": ["circuit breaker", "circuit breakers", "breaker", "breakers"],
    "switchgear": ["switchgear", "switchgears", "metal-clad", "metal clad", "assembly", "assemblies"],
    "protective relay": ["protective relay", "protective relays", "relay", "relays"],
    "metering": ["metering", "meter", "meters", "power meter", "power metering"],
}

_SUPPLIER_CLAIM_RE = re.compile(
    r"\b(?:meets?\s+or\s+exceeds?|conforms?\s+to|complies?\s+with|in\s+accordance\s+with|"
    r"certified\s+to|listed\s+(?:to|per)|exceeds?\s+(?:the\s+)?(?:standard|requirements?)|"
    r"world\s+leader|design\s+leadership)\b",
    re.IGNORECASE,
)
_STD_CODE_RE = re.compile(
    r"\b((?:IEEE|ANSI|NEMA|NFPA|UL|IEC|CSA|ASTM|NETA|IBC|CBC)\s*[A-Z]*\d[\w.\-/]*)\b",
    re.IGNORECASE,
)
_STD_BODY_RE = re.compile(
    r"\b(IEEE|ANSI|NEMA|NFPA|UL|IEC|CSA|ASTM|NETA)\b",
    re.IGNORECASE,
)


def extract_condition_subject(
    condition_text: str,
    attribute_hint: Optional[str] = None,
) -> tuple[str, list[str]]:
    """Extract primary subject noun phrase and simple singular/plural synonyms from condition text."""
    text = condition_text.strip()
    # Try before modal verb first
    m_pre = re.match(
        r"^(?:[A-Za-z]\.|\d+\.)?\s*(.+?)\s+\b(?:shall|must|should|may|will|is|are)\b",
        text,
        re.IGNORECASE,
    )
    cand = ""
    if m_pre:
        cand = m_pre.group(1)
    else:
        m_imp = re.match(
            r"^(?:[A-Za-z]\.|\d+\.)?\s*(?:provide|furnish|install|submit|design\s+and\s+construct|design|construct|supply|include)\s+(.+?)(?:\s+(?:with|on|for|at|per|in|of|prior|to|from)\b|[,.;]|$)",
            text,
            re.IGNORECASE,
        )
        if m_imp:
            cand = m_imp.group(1)

    cand = re.sub(r"^(?:the|a|an|all|each|one|new|any|minimum|maximum)\s+", "", cand.strip(), flags=re.IGNORECASE)
    cand = cand.strip(" ,.;:")
    cand_low = cand.lower()

    if not cand_low and attribute_hint:
        cand_low = attribute_hint.replace("_", " ").strip().lower()
        cand = cand_low

    if not cand_low:
        return "", []

    # Check known electrical subject synonym groups
    for key, syns in _SUBJECT_SYNONYMS.items():
        if key in cand_low or (key == "metering" and "meter" in cand_low):
            return key, syns

    # Generic variants: full phrase + singular/plural + last 2 words if long
    words = [w for w in re.findall(r"[a-z0-9\-]+", cand_low) if w not in {"the", "a", "an", "of", "and"}]
    variants = [cand_low]
    if len(words) >= 2:
        tail2 = " ".join(words[-2:])
        if tail2 not in variants:
            variants.append(tail2)
    head = words[-1] if words else cand_low
    if len(words) == 1:
        if head.endswith("s") and len(head) > 3:
            variants.append(head[:-1])
        else:
            variants.append(head + "s")
    return cand_low, list(dict.fromkeys(variants))


def quote_mentions_subject(quote_text: str, subject_variants: list[str]) -> bool:
    """Return True if any subject variant appears in quote_text."""
    if not subject_variants:
        return True
    low = quote_text.lower()
    for v in subject_variants:
        if re.search(rf"(?<![a-z0-9]){re.escape(v.lower())}(?![a-z0-9])", low):
            return True
    return False


def _missing_standards_in_claim(condition_text: str, quote_text: str) -> list[str]:
    """Check whether standard codes/bodies required by condition appear in a supplier claim quote."""
    codes = _STD_CODE_RE.findall(condition_text)
    q_norm = re.sub(r"\s+", "", quote_text.upper())
    missing: list[str] = []
    if codes:
        for code in codes:
            c_norm = re.sub(r"\s+", "", code.upper())
            # Also match bare number like C37.20.2 if IEEE C37.20.2 requested
            bare = re.sub(r"^(?:IEEE|ANSI|NEMA|NFPA|UL|IEC|CSA|ASTM|NETA|IBC|CBC)", "", c_norm)
            if c_norm not in q_norm and (not bare or bare not in q_norm):
                missing.append(code)
        return missing

    bodies = list(dict.fromkeys(b.upper() for b in _STD_BODY_RE.findall(condition_text)))
    if bodies:
        q_bodies = {b.upper() for b in _STD_BODY_RE.findall(quote_text)}
        return [b for b in bodies if b not in q_bodies]
    return []


def classify_evidence_strength(
    condition: AtomicCondition,
    verified_citations: list[Citation],
    numeric_result: Optional[NumericComparisonResult],
    subject_matched: bool,
) -> Optional[Literal["direct", "supplier_claim", "inferential"]]:
    """Classify verified supplier evidence as direct, supplier_claim, or inferential."""
    if not verified_citations:
        return None
    if not subject_matched:
        return "inferential"
    if condition.kind == "numeric" and numeric_result is not None and numeric_result.result in ("satisfied", "violated"):
        return "direct"
    combined = " ".join(c.quote for c in verified_citations)
    if _SUPPLIER_CLAIM_RE.search(combined):
        return "supplier_claim"
    return "direct"


_MANDATORY_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+(?:,\d{3})*(?:\.\d+)?)?)\s*(?:[-°]?\s*)"
    r"(kV|kvac|kvdc|VAC|VDC|kVA|MVA|kW|MW|kA|Hz|MHz|kHz|cycles?|volts?|amperes?|amps?|"
    r"inches?|inch|feet|ft|mm|cm|percent|%|ohms?|dB|years?|months?|days?|hours?|minutes?|seconds?|BIL|V|A|C|F)\b",
    re.IGNORECASE,
)

_UNIT_SCALE_MAP: dict[str, tuple[str, float]] = {
    "v": ("volt", 1.0),
    "volt": ("volt", 1.0),
    "volts": ("volt", 1.0),
    "vac": ("volt", 1.0),
    "vdc": ("volt", 1.0),
    "kv": ("volt", 1000.0),
    "kvac": ("volt", 1000.0),
    "kvdc": ("volt", 1000.0),
    "a": ("amp", 1.0),
    "amp": ("amp", 1.0),
    "amps": ("amp", 1.0),
    "ampere": ("amp", 1.0),
    "amperes": ("amp", 1.0),
    "ka": ("amp", 1000.0),
    "hz": ("freq", 1.0),
    "khz": ("freq", 1000.0),
    "mhz": ("freq", 1_000_000.0),
    "cycle": ("cycle", 1.0),
    "cycles": ("cycle", 1.0),
    "w": ("watt", 1.0),
    "kw": ("watt", 1000.0),
    "mw": ("watt", 1_000_000.0),
    "va": ("va", 1.0),
    "kva": ("va", 1000.0),
    "mva": ("va", 1_000_000.0),
    "in": ("inch", 1.0),
    "inch": ("inch", 1.0),
    "inches": ("inch", 1.0),
    "ft": ("ft", 1.0),
    "feet": ("ft", 1.0),
    "mm": ("mm", 1.0),
    "cm": ("cm", 1.0),
    "c": ("temp_c", 1.0),
    "f": ("temp_f", 1.0),
    "%": ("pct", 1.0),
    "percent": ("pct", 1.0),
    "ohm": ("ohm", 1.0),
    "ohms": ("ohm", 1.0),
    "db": ("db", 1.0),
    "bil": ("bil", 1.0),
    "year": ("year", 1.0),
    "years": ("year", 1.0),
    "month": ("month", 1.0),
    "months": ("month", 1.0),
    "day": ("day", 1.0),
    "days": ("day", 1.0),
    "hour": ("hour", 1.0),
    "hours": ("hour", 1.0),
    "minute": ("minute", 1.0),
    "minutes": ("minute", 1.0),
    "second": ("second", 1.0),
    "seconds": ("second", 1.0),
}

_PHASE_COUNT_RE = re.compile(
    r"\b(?:(single|1|two|2|three|3|four|4)[-\s]+(phase|wire|pole)s?|([123])\s*(?:ph|φ))\b",
    re.IGNORECASE,
)
_PHASE_WORD_NUM = {"single": "1", "1": "1", "two": "2", "2": "2", "three": "3", "3": "3", "four": "4", "4": "4"}

_QUALIFIER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("revenue-grade", re.compile(r"\brevenue[-\s]+grade\b", re.IGNORECASE)),
    ("arc-resistant", re.compile(r"\barc[-\s]+resistant\b", re.IGNORECASE)),
    ("tamper-resistant", re.compile(r"\btamper[-\s]+resistant\b", re.IGNORECASE)),
    ("dead-front", re.compile(r"\bdead[-\s]+front\b", re.IGNORECASE)),
    ("front-and-rear-accessible", re.compile(r"\bfront[-\s]+and[-\s]+rear[-\s]+accessible\b", re.IGNORECASE)),
    ("copper", re.compile(r"\bcopper\b", re.IGNORECASE)),
    ("silver-plated", re.compile(r"\bsilver[-\s]+plated\b", re.IGNORECASE)),
    ("tin-plated", re.compile(r"\btin[-\s]+plated\b", re.IGNORECASE)),
    ("aluminum", re.compile(r"\baluminum\b", re.IGNORECASE)),
    ("drawout", re.compile(r"\bdraw[-\s]?out\b", re.IGNORECASE)),
    ("sf6", re.compile(r"\bsf[-\s]?6\b", re.IGNORECASE)),
    ("vacuum", re.compile(r"\bvacuum\b", re.IGNORECASE)),
    ("seismic", re.compile(r"\bseismic\b", re.IGNORECASE)),
    ("dielectric", re.compile(r"\bdielectric\b", re.IGNORECASE)),
    ("prior to fabrication", re.compile(r"\bprior\s+to\s+fabrication\b", re.IGNORECASE)),
    ("main incoming section", re.compile(r"\bmain\s+incoming\s+section\b", re.IGNORECASE)),
    ("low pressure alarm", re.compile(r"\blow[-\s]+pressure\s+alarms?\b", re.IGNORECASE)),
    ("ul listed", re.compile(r"\bul[-\s]+listed\b", re.IGNORECASE)),
]


def _extract_scaled_num_units(text: str) -> list[tuple[str, str, float]]:
    """Return list of (surface_label, unit_family, scaled_value)."""
    items: list[tuple[str, str, float]] = []
    for m in _MANDATORY_NUM_UNIT_RE.finditer(text):
        raw_num, raw_unit = m.group(1), m.group(2)
        unit_info = _UNIT_SCALE_MAP.get(raw_unit.lower())
        if not unit_info:
            continue
        fam, mult = unit_info
        surface = m.group(0).strip()
        if "/" in raw_num:
            parts = [p.strip().replace(",", "") for p in raw_num.split("/")]
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue
            if fam in ("inch", "mm", "cm") and len(vals) == 2 and vals[1] != 0 and vals[0] < vals[1]:
                items.append((surface, fam, (vals[0] / vals[1]) * mult))
            else:
                for v in vals:
                    items.append((surface, fam, v * mult))
        else:
            try:
                v = float(raw_num.replace(",", ""))
            except ValueError:
                continue
            items.append((surface, fam, v * mult))
    return items


def _extract_phase_tokens(text: str) -> list[tuple[str, str]]:
    """Return list of (surface_label, canonical_key) e.g. ('three phase', '3-phase')."""
    out: list[tuple[str, str]] = []
    for m in _PHASE_COUNT_RE.finditer(text):
        surface = m.group(0).strip()
        if m.group(1) and m.group(2):
            num_key = _PHASE_WORD_NUM.get(m.group(1).lower(), m.group(1).lower())
            kind_key = m.group(2).lower()
        else:
            num_key = m.group(3)
            kind_key = "phase"
        out.append((surface, f"{num_key}-{kind_key}"))
    return out


def extract_mandatory_tokens(condition_text: str) -> list[str]:
    """Deterministically extract mandatory tokens (num+unit, phase counts, standards, qualifiers)."""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(lbl: str) -> None:
        k = lbl.lower()
        if k not in seen:
            seen.add(k)
            tokens.append(lbl)

    for surface, _, _ in _extract_scaled_num_units(condition_text):
        _add(surface)
    for surface, _ in _extract_phase_tokens(condition_text):
        _add(surface)
    for code in _STD_CODE_RE.findall(condition_text):
        _add(code.strip())
    for q_name, pat in _QUALIFIER_PATTERNS:
        if pat.search(condition_text):
            _add(q_name)
    return tokens


def find_missing_mandatory_tokens(condition_text: str, quote_text: str) -> list[str]:
    """Return mandatory tokens from condition_text that are absent from quote_text."""
    missing: list[str] = []
    seen_missing: set[str] = set()

    def _mark(lbl: str) -> None:
        k = lbl.lower()
        if k not in seen_missing:
            seen_missing.add(k)
            missing.append(lbl)

    # 1. Numbers + units (compare within same unit family with SI scaling)
    quote_num_units = _extract_scaled_num_units(quote_text)
    for surface, fam, val in _extract_scaled_num_units(condition_text):
        tol = max(1e-6, 1e-4 * abs(val))
        if not any(q_fam == fam and abs(q_val - val) <= tol for _, q_fam, q_val in quote_num_units):
            _mark(surface)

    # 2. Phase / wire / pole counts
    quote_phases = {key for _, key in _extract_phase_tokens(quote_text)}
    for surface, key in _extract_phase_tokens(condition_text):
        if key not in quote_phases:
            _mark(surface)

    # 3. Standard codes
    q_compact = re.sub(r"[\s\-]+", "", quote_text.upper())
    for code in _STD_CODE_RE.findall(condition_text):
        c_compact = re.sub(r"[\s\-]+", "", code.upper())
        bare = re.sub(r"^(?:IEEE|ANSI|NEMA|NFPA|UL|IEC|CSA|ASTM|NETA|IBC|CBC)", "", c_compact)
        if c_compact not in q_compact and (not bare or bare not in q_compact):
            _mark(code.strip())

    # 4. Named qualifiers
    for q_name, pat in _QUALIFIER_PATTERNS:
        if pat.search(condition_text) and not pat.search(quote_text):
            _mark(q_name)

    return missing


def _numbers_match_in_target(quote: str, target: str) -> bool:
    """Require every numeric token in a cited quote to appear verbatim in target text."""
    q_nums = _NUM_TOKEN_RE.findall(quote)
    if not q_nums:
        return True
    t_nums = set(_NUM_TOKEN_RE.findall(target))
    return all(n in t_nums for n in q_nums)


def verify_quote_on_page(quote: str, page: PageIR, threshold: float = 0.92) -> tuple[bool, float]:
    """Verify verbatim quote exists on the cited page (fuzzy ratio >= threshold and numbers exact)."""
    norm_q = normalize_text(quote)
    if not norm_q or len(norm_q) < 4:
        return False, 0.0
    norm_page = page.normalized_text
    if not norm_page:
        return False, 0.0
    if norm_q.lower() in norm_page.lower():
        return True, 1.0
    if not _numbers_match_in_target(norm_q, norm_page):
        return False, 0.0
    ratio = fuzz.partial_ratio(norm_q.lower(), norm_page.lower()) / 100.0
    return ratio >= threshold, round(ratio, 4)


def verify_quote_in_chunk(quote: str, chunk: Chunk, threshold: float = 0.92) -> tuple[bool, float]:
    """Verify verbatim quote exists inside the cited chunk (fuzzy ratio >= threshold and numbers exact)."""
    norm_q = normalize_text(quote)
    if not norm_q or len(norm_q) < 4:
        return False, 0.0
    if norm_q.lower() in chunk.text.lower():
        return True, 1.0
    if not _numbers_match_in_target(norm_q, chunk.text):
        return False, 0.0
    ratio = fuzz.partial_ratio(norm_q.lower(), chunk.text.lower()) / 100.0
    return ratio >= threshold, round(ratio, 4)


def verify_and_build_condition_result(
    condition: AtomicCondition,
    judge_out: JudgeLLMOutput,
    retrieved_chunks: list[Chunk],
    supplier_doc: DocumentIR,
    numeric_result: Optional[NumericComparisonResult] = None,
    llm: Optional[LLMClient] = None,
    enable_entailment: bool = True,
    quote_threshold: float = 0.92,
    evidence_ref_map: Optional[dict[str, tuple[Chunk, str]]] = None,
    spec_paragraph_text: Optional[str] = None,
) -> tuple[ConditionResult, dict[str, float | int | None]]:
    """Apply Section 9.7 deterministic verification rules and return ConditionResult + calibration signals."""
    page_map = {p.page_number: p for p in supplier_doc.pages}
    chunk_map = {c.chunk_id: c for c in retrieved_chunks}

    status = judge_out.status
    reasoning = judge_out.reasoning.strip()
    review_reasons: list[ReviewReason] = []
    if judge_out.review_reason and judge_out.review_reason in ReviewReason._value2member_map_:
        review_reasons.append(ReviewReason(judge_out.review_reason))

    # 1. Quote-by-reference assembly + deterministic safety verification
    verified_citations: list[Citation] = []
    any_low_quality_page = False
    best_match_ratio = 0.0

    if judge_out.evidence_ids and evidence_ref_map:
        seen_quotes: set[tuple[int, str]] = set()
        for eid in judge_out.evidence_ids:
            ref = evidence_ref_map.get(eid)
            if not ref:
                continue
            ch, exact_line = ref
            page = page_map.get(ch.page)
            ok_chunk, r_chunk = verify_quote_in_chunk(exact_line, ch, threshold=quote_threshold)
            ok_page, r_page = (
                verify_quote_on_page(exact_line, page, threshold=quote_threshold)
                if page
                else (False, 0.0)
            )
            best_r = max(r_chunk, r_page)
            best_match_ratio = max(best_match_ratio, best_r)
            if ok_chunk or ok_page:
                key = (ch.page, exact_line)
                if key in seen_quotes:
                    continue
                seen_quotes.add(key)
                if page and page.low_text_quality:
                    any_low_quality_page = True
                verified_citations.append(
                    Citation(
                        doc_id=supplier_doc.doc_id,
                        doc_name=supplier_doc.doc_name,
                        page=ch.page,
                        quote=exact_line,
                        chunk_id=ch.chunk_id,
                        verified=True,
                        match_ratio=best_r,
                    )
                )

    if not verified_citations and judge_out.quote and judge_out.quote.strip():
        candidate_chunks = [chunk_map[cid] for cid in judge_out.supporting_chunk_ids if cid in chunk_map]
        if not candidate_chunks:
            candidate_chunks = retrieved_chunks
        for ch in candidate_chunks:
            page = page_map.get(ch.page)
            ok_chunk, r_chunk = verify_quote_in_chunk(judge_out.quote, ch, threshold=quote_threshold)
            ok_page, r_page = (
                verify_quote_on_page(judge_out.quote, page, threshold=quote_threshold)
                if page
                else (False, 0.0)
            )
            best_r = max(r_chunk, r_page)
            best_match_ratio = max(best_match_ratio, best_r)
            if ok_chunk or ok_page:
                if page and page.low_text_quality:
                    any_low_quality_page = True
                verified_citations.append(
                    Citation(
                        doc_id=supplier_doc.doc_id,
                        doc_name=supplier_doc.doc_name,
                        page=ch.page,
                        quote=normalize_text(judge_out.quote),
                        chunk_id=ch.chunk_id,
                        verified=True,
                        match_ratio=best_r,
                    )
                )
                break

    citation_verified = len(verified_citations) > 0
    if status in (Status.complies, Status.deviates) and not citation_verified:
        status = Status.needs_human_review
        if ReviewReason.citation_unverified not in review_reasons:
            review_reasons.append(ReviewReason.citation_unverified)
        reasoning = f"Downgraded to human review: cited quote could not be verified on page. ({reasoning})"

    # 2. Deterministic numeric cross-check
    numeric_agreement: Optional[int] = None
    found_value = numeric_result.found_value if numeric_result else None
    found_unit = numeric_result.found_unit if numeric_result else None

    if condition.kind == "numeric" and numeric_result is not None:
        if numeric_result.conflicting:
            status = Status.needs_human_review
            if ReviewReason.conflicting_evidence not in review_reasons:
                review_reasons.append(ReviewReason.conflicting_evidence)
            if ReviewReason.numeric_conflict not in review_reasons:
                review_reasons.append(ReviewReason.numeric_conflict)
            reasoning = f"{numeric_result.details} ({numeric_result.arithmetic})"
            numeric_agreement = 0
        elif numeric_result.result in ("satisfied", "violated"):
            expected_status = Status.complies if numeric_result.result == "satisfied" else Status.deviates
            # Check if we have a verified quote in the numeric candidate's chunk
            if not verified_citations and numeric_result.supporting_chunk_ids:
                num_cid = numeric_result.supporting_chunk_ids[0]
                if num_cid in chunk_map:
                    num_ch = chunk_map[num_cid]
                    snippet = num_ch.text[:180]
                    page = page_map.get(num_ch.page)
                    ok_p, r_p = verify_quote_on_page(snippet, page, threshold=quote_threshold) if page else (True, 1.0)
                    if ok_p:
                        verified_citations.append(
                            Citation(
                                doc_id=supplier_doc.doc_id,
                                doc_name=supplier_doc.doc_name,
                                page=num_ch.page,
                                quote=snippet,
                                chunk_id=num_ch.chunk_id,
                                verified=True,
                                match_ratio=r_p,
                            )
                        )
                        citation_verified = True
                        best_match_ratio = max(best_match_ratio, r_p)

            if status == expected_status:
                numeric_agreement = 1
            else:
                numeric_agreement = 0
                if citation_verified:
                    # Section 9.7: code wins when numeric engine has a verified quote
                    status = expected_status
                    reasoning = f"Deterministic unit check overrides judge: {numeric_result.arithmetic}."
                else:
                    status = Status.needs_human_review
                    if ReviewReason.numeric_conflict not in review_reasons:
                        review_reasons.append(ReviewReason.numeric_conflict)
                    reasoning = f"Numeric engine ({numeric_result.result}) disagrees with judge without verified quote."

    # 3. Optional cheap entailment verifier
    verifier_agreement: Optional[int] = None
    if (
        enable_entailment
        and llm is not None
        and status in (Status.complies, Status.deviates)
        and verified_citations
    ):
        try:
            combined_quote = " ".join(c.quote for c in verified_citations[:3])
            ent = llm.chat_json(
                "entailment",
                {
                    "condition_text": condition.text,
                    "quote": combined_quote,
                },
                EntailmentLLMOutput,
                max_tokens=256,
            )
            agrees = (status == Status.complies and ent.relation == "supports") or (
                status == Status.deviates and ent.relation == "contradicts"
            )
            verifier_agreement = 1 if agrees else 0
            if not agrees:
                status = Status.needs_human_review
                if ReviewReason.judge_verifier_disagreement not in review_reasons:
                    review_reasons.append(ReviewReason.judge_verifier_disagreement)
                reasoning = f"Judge/entailment disagreement ({ent.relation}: {ent.rationale})."
        except LLMError:
            verifier_agreement = None

    # 4. Placeholder or low-text-quality checks
    if condition.has_unresolved_placeholder:
        status = Status.needs_human_review
        if ReviewReason.unresolved_placeholder not in review_reasons:
            review_reasons.append(ReviewReason.unresolved_placeholder)
        reasoning = "Specification paragraph contains unresolved bracketed placeholder [...]."

    if any_low_quality_page:
        status = Status.needs_human_review
        if ReviewReason.low_text_quality not in review_reasons:
            review_reasons.append(ReviewReason.low_text_quality)
        reasoning = f"Evidence originates from low-text-quality/OCR page; verify manually. ({reasoning})"

    # 5. Brand-named / basis-of-design substitution policy
    is_brand, sub_policy = detect_brand_named_condition(
        condition.text, spec_paragraph_text or condition.spec_citation.quote
    )
    numeric_violated = (
        condition.kind == "numeric"
        and numeric_result is not None
        and numeric_result.result == "violated"
    )
    if (
        is_brand
        and sub_policy == "allowed_or_silent"
        and status == Status.deviates
        and not numeric_violated
    ):
        status = Status.needs_human_review
        if ReviewReason.brand_substitution not in review_reasons:
            review_reasons.append(ReviewReason.brand_substitution)
        reasoning = (
            f"Basis-of-design brand-named requirement (substitutions not explicitly forbidden); "
            f"alternate manufacturer requires human review. ({reasoning})"
        )

    # 6. Subject-match guard & evidence_strength classification
    subject_lbl, subject_variants = extract_condition_subject(condition.text, condition.attribute)
    combined_quote_txt = " ".join(c.quote for c in verified_citations)
    subject_matched = (
        quote_mentions_subject(combined_quote_txt, subject_variants)
        if verified_citations
        else True
    )
    if status == Status.complies and verified_citations and subject_variants and not subject_matched:
        status = Status.needs_human_review
        if ReviewReason.evidence_not_subject_specific not in review_reasons:
            review_reasons.append(ReviewReason.evidence_not_subject_specific)
        reasoning = (
            f"Cited evidence does not explicitly mention condition subject '{subject_lbl}'. ({reasoning})"
        )

    evidence_strength = classify_evidence_strength(
        condition=condition,
        verified_citations=verified_citations,
        numeric_result=numeric_result,
        subject_matched=subject_matched,
    )

    # For kind=standard where evidence is only a supplier_claim, keep complies only if same standard is named
    if (
        condition.kind == "standard"
        and status == Status.complies
        and verified_citations
        and evidence_strength == "supplier_claim"
    ):
        missing_stds = _missing_standards_in_claim(condition.text, combined_quote_txt)
        if missing_stds:
            status = Status.needs_human_review
            if ReviewReason.ambiguous_requirement not in review_reasons:
                review_reasons.append(ReviewReason.ambiguous_requirement)
            reasoning = (
                f"Supplier conformance claim does not explicitly name required standard(s) "
                f"{', '.join(missing_stds)}. ({reasoning})"
            )

    # 6b. Required-token coverage guard for complies
    if status == Status.complies and verified_citations:
        missing_tokens = find_missing_mandatory_tokens(condition.text, combined_quote_txt)
        if missing_tokens:
            status = Status.needs_human_review
            if ReviewReason.partial_evidence not in review_reasons:
                review_reasons.append(ReviewReason.partial_evidence)
            reasoning = (
                f"Cited evidence covers only part of condition; missing mandatory token(s): "
                f"{', '.join(missing_tokens)}. ({reasoning})"
            )

    # 7. Non-mandatory modality safeguard (Trap #10: "should"/"may" never causes deviates)
    if not condition.mandatory and status == Status.deviates:
        status = Status.complies
        reasoning = f"Advisory (non-mandatory 'should/may') condition not met; logged as note: {reasoning}"

    signals = {
        "citation_verified": 1 if citation_verified else 0,
        "match_ratio": best_match_ratio,
        "numeric_agreement": numeric_agreement,
        "verifier_agreement": verifier_agreement,
        "judge_self_confidence": judge_out.self_confidence,
        "low_text_quality": 1 if any_low_quality_page else 0,
        "unresolved_placeholder": 1 if condition.has_unresolved_placeholder else 0,
        "has_conflict": 1 if ReviewReason.numeric_conflict in review_reasons or ReviewReason.conflicting_evidence in review_reasons else 0,
    }

    res = ConditionResult(
        condition_id=condition.condition_id,
        requirement_id=condition.requirement_id,
        text=condition.text,
        kind=condition.kind,
        mandatory=condition.mandatory,
        attribute=condition.attribute,
        operator=condition.operator,
        required_value=condition.required_value,
        required_unit=condition.required_unit,
        found_value=found_value,
        found_unit=found_unit,
        status=status,
        evidence_strength=evidence_strength,
        spec_citation=condition.spec_citation,
        supplier_citations=verified_citations,
        reasoning=reasoning,
        confidence=round(judge_out.self_confidence, 4),
        review_reasons=review_reasons,
        duplicates=list(condition.duplicates),
    )
    return res, signals


def rollup_requirement(
    req: SpecRequirement,
    cond_results: list[ConditionResult],
) -> RequirementResult:
    """Roll up atomic condition statuses and confidences to parent RequirementResult (Section 9.7)."""
    mandatory_conds = [c for c in cond_results if c.mandatory]
    active = mandatory_conds if mandatory_conds else cond_results

    if not mandatory_conds:
        # Purely advisory requirement never deviates
        if any(c.status == Status.needs_human_review for c in cond_results):
            status = Status.needs_human_review
        else:
            status = Status.complies
    else:
        statuses = {c.status for c in mandatory_conds}
        if Status.deviates in statuses:
            status = Status.deviates
        elif Status.needs_human_review in statuses:
            status = Status.needs_human_review
        elif Status.missing in statuses:
            status = Status.missing
        else:
            status = Status.complies

    confs = [c.confidence for c in active] if active else [1.0]
    req_conf = round(min(confs), 4)

    reasons: list[ReviewReason] = []
    for c in cond_results:
        for r in c.review_reasons:
            if r not in reasons:
                reasons.append(r)

    return RequirementResult(
        requirement_id=req.requirement_id,
        spec_section=req.spec_section,
        text=req.text,
        mandatory=req.mandatory,
        status=status,
        conditions=cond_results,
        confidence=req_conf,
        review_reasons=reasons,
    )
