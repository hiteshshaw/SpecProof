"""Whole-document lexical absence check before finalizing a condition as `missing`."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from specproof.compliance.verifier import extract_condition_subject
from specproof.ingest.spec_parser import _detect_repeated_headers_footers, _normalize_edge_line
from specproof.schemas import AtomicCondition, Chunk, DocumentIR

_COMMON_SINGLE_WORDS = {
    "the", "shall", "must", "should", "may", "be", "of", "on", "a", "an", "for",
    "with", "and", "or", "to", "in", "is", "are", "as", "by", "at", "from", "all",
    "have", "has", "provide", "provided", "not", "less", "than", "minimum", "least",
    "maximum", "up", "used", "other", "including", "shown", "needed", "new", "parts",
    "system", "switchgear", "equipment", "enclosure", "switch", "manufacturer",
    "electrical", "engineer", "rated", "current", "voltage", "power", "bus",
    "design", "construct", "install", "placed", "match", "relative", "service",
    "it", "base", "one", "set", "each", "any", "per", "complete", "details",
    "provisions", "required", "require", "operating", "operate", "utilize",
    "certified", "accordance", "latest", "applicable", "specifications",
}

_STD_CODE_PHRASE_RE = re.compile(
    r"\b((?:IEEE|ANSI|NEMA|NFPA|UL|IEC|CSA|ASTM|NETA|IBC|CBC)\s*[A-Z]*\d[\w.\-/]*)\b",
    re.IGNORECASE,
)


@dataclass
class AbsenceScanResult:
    """Result of scanning unretrieved chunks for missed phrase/multi-term hits."""

    hit_chunks: list[Chunk]
    hit_pages: list[int]
    searched_terms: list[str]


def build_absence_search_groups(
    condition: AtomicCondition,
    subject_phrase: str = "",
    subject_variants: Optional[list[str]] = None,
) -> tuple[list[str], list[str], list[str]]:
    """Build (subject_phrases, distinguishing_phrases, distinguishing_terms) for lexical scan."""
    if not subject_phrase and not subject_variants:
        subject_phrase, subject_variants = extract_condition_subject(
            condition.text, condition.attribute
        )

    subject_phrases: list[str] = []
    subject_words: set[str] = set()

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower()).replace("-", " ")

    if subject_phrase:
        ns = _norm(subject_phrase)
        if ns and ns not in subject_phrases:
            subject_phrases.append(ns)
        subject_words.update(w for w in ns.split() if len(w) >= 2)
    for sv in subject_variants or []:
        nsv = _norm(sv)
        if nsv and nsv not in subject_phrases:
            subject_phrases.append(nsv)
        subject_words.update(w for w in nsv.split() if len(w) >= 2)

    distinguishing_phrases: list[str] = []
    distinguishing_terms: list[str] = []

    def add_dist_phrase(p: str) -> None:
        cleaned = _norm(p)
        words = cleaned.split()
        if len(words) < 2:
            return
        # Never treat a phrase composed purely of subject words as distinguishing
        if all(w in subject_words for w in words):
            return
        if cleaned not in distinguishing_phrases and cleaned not in subject_phrases:
            distinguishing_phrases.append(cleaned)

    if condition.attribute:
        add_dist_phrase(condition.attribute.replace("_", " "))
    if condition.required_value and condition.required_unit:
        add_dist_phrase(f"{condition.required_value} {condition.required_unit}")
    for m in _STD_CODE_PHRASE_RE.findall(condition.text):
        add_dist_phrase(m)

    # Extract distinguishing content tokens & adjacent 2-word key phrases from condition text
    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\.\-/]*", condition.text.lower())
    content_tokens: list[str] = []
    for tok in raw_tokens:
        t = tok.strip(".,;:()\"'”’")
        t_parts = [p for p in t.replace("-", " ").split() if len(p) >= 2]
        if len(t) >= 2 and t not in _COMMON_SINGLE_WORDS and not all(
            p in subject_words or p in _COMMON_SINGLE_WORDS for p in t_parts
        ):
            content_tokens.append(t)
            if t not in distinguishing_terms:
                distinguishing_terms.append(t)

    for i in range(len(content_tokens) - 1):
        add_dist_phrase(f"{content_tokens[i]} {content_tokens[i + 1]}")

    return subject_phrases, distinguishing_phrases, distinguishing_terms


def build_absence_search_inputs(
    condition: AtomicCondition,
    subject_phrase: str = "",
    subject_variants: Optional[list[str]] = None,
) -> tuple[list[str], list[str]]:
    """Build key phrases and distinct key terms for whole-document lexical scan."""
    subj_phrases, dist_phrases, dist_terms = build_absence_search_groups(
        condition, subject_phrase, subject_variants
    )
    phrases = list(dict.fromkeys(dist_phrases + subj_phrases))
    return phrases, dist_terms


def _has_boundary_match(candidate: str, norm_text: str) -> bool:
    cand_norm = candidate.replace("-", " ").strip()
    if not cand_norm:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(cand_norm)}(?![a-z0-9])", norm_text))


def _collect_doc_frequency_context(
    all_chunks: list[Chunk],
    supplier_doc: Optional[DocumentIR],
) -> tuple[dict[int, str], set[str]]:
    """Collect normalized per-page text and repeated running header/footer edge signatures."""
    repeated_edges: set[str] = set()
    page_texts: dict[int, str] = {}

    if supplier_doc is not None and supplier_doc.pages:
        repeated_edges = {
            e.replace("-", " ") for e in _detect_repeated_headers_footers(supplier_doc)
        }
        for page in supplier_doc.pages:
            page_texts[page.page_number] = page.raw_text.lower().replace("-", " ")
    else:
        by_page: dict[int, list[str]] = {}
        for ch in all_chunks:
            by_page.setdefault(ch.page, []).append(ch.text)
        for pg, parts in sorted(by_page.items()):
            joined = "\n".join(parts)
            page_texts[pg] = joined.lower().replace("-", " ")
        if len(by_page) >= 2:
            edge_counts: Counter[str] = Counter()
            for parts in by_page.values():
                lines = [ln.strip() for part in parts for ln in part.splitlines() if ln.strip()]
                if not lines:
                    continue
                edges = lines[:2] + lines[-2:]
                seen = {_normalize_edge_line(ln).replace("-", " ") for ln in edges if len(ln) >= 4}
                for s in seen:
                    edge_counts[s] += 1
            repeated_edges = {sig for sig, cnt in edge_counts.items() if cnt >= 2}

    return page_texts, repeated_edges


def scan_document_for_absence(
    condition: AtomicCondition,
    all_chunks: list[Chunk],
    retrieved_chunks: list[Chunk],
    subject_phrase: str = "",
    subject_variants: Optional[list[str]] = None,
    max_hits: int = 3,
    supplier_doc: Optional[DocumentIR] = None,
    max_page_df_ratio: float = 0.30,
) -> AbsenceScanResult:
    """Scan unretrieved chunks for distinguishing hits outside top-k, ignoring headers/footers and >30% DF terms."""
    subj_phrases, dist_phrases, dist_terms = build_absence_search_groups(
        condition, subject_phrase, subject_variants
    )
    page_texts, repeated_edges = _collect_doc_frequency_context(all_chunks, supplier_doc)
    total_pages = len(page_texts)

    def _is_filtered(cand: str) -> bool:
        if repeated_edges and any(_has_boundary_match(cand, edge) for edge in repeated_edges):
            return True
        if total_pages >= 2:
            df = sum(1 for txt in page_texts.values() if _has_boundary_match(cand, txt))
            if df >= 2 and (df / total_pages) > max_page_df_ratio:
                return True
        return False

    filtered_subj_phrases = [p for p in subj_phrases if not _is_filtered(p)]
    filtered_dist_phrases = [p for p in dist_phrases if not _is_filtered(p)]
    filtered_dist_terms = [t for t in dist_terms if not _is_filtered(t)]

    searched = list(dict.fromkeys(filtered_dist_phrases + filtered_dist_terms + filtered_subj_phrases))
    retrieved_ids = {c.chunk_id for c in retrieved_chunks}

    scored_hits: list[tuple[int, Chunk]] = []
    for ch in all_chunks:
        if ch.chunk_id in retrieved_ids:
            continue
        if repeated_edges:
            kept_lines = [
                ln
                for ln in ch.text.splitlines()
                if _normalize_edge_line(ln).replace("-", " ") not in repeated_edges
            ]
            norm_low = "\n".join(kept_lines).lower().replace("-", " ")
        else:
            norm_low = ch.text.lower().replace("-", " ")
        if not norm_low.strip():
            continue

        dist_phrase_hits = sum(1 for ph in filtered_dist_phrases if _has_boundary_match(ph, norm_low))
        dist_term_hits = sum(1 for t in filtered_dist_terms if _has_boundary_match(t, norm_low))
        subj_hits = sum(1 for sp in filtered_subj_phrases if _has_boundary_match(sp, norm_low))

        # Subject synonyms alone never count as a hit; require at least one distinguishing hit
        if dist_phrase_hits == 0 and dist_term_hits == 0:
            continue

        if dist_phrase_hits >= 1 or dist_term_hits >= 2 or (subj_hits >= 1 and dist_term_hits >= 1):
            score = dist_phrase_hits * 3 + dist_term_hits + subj_hits
            scored_hits.append((score, ch))

    scored_hits.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [ch for _, ch in scored_hits[:max_hits]]
    hit_pages = sorted({ch.page for _, ch in scored_hits})
    return AbsenceScanResult(
        hit_chunks=top_chunks,
        hit_pages=hit_pages,
        searched_terms=searched,
    )

