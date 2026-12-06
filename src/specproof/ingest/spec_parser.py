"""CSI specification parser: strips editor notes/headers, detects hierarchy, modality, and placeholders."""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal, Optional

from specproof.ingest.loaders import normalize_text
from specproof.schemas import DocumentIR, SpecParagraph

_PART_RE = re.compile(
    r"^\s*(PART\s+[123]\s*(?:[:.\-–—]\s*[A-Za-z][A-Za-z0-9\s/&,–—-]{1,50}|"
    r"\s+(?:GENERAL|PRODUCTS|EXECUTION)\b.*))$",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"^\s*(\d+\.\d+(?:\.\d+)?)\s+(.+)$")
_SUBPARA_RE = re.compile(r"^\s*([A-Z]\.|[a-z]\.|\d+\.)\s+(.+)$")
_ASTERISK_FENCE_RE = re.compile(r"\*{4,}")
_NOTE_PREFIX_RE = re.compile(
    r"^\s*(?:SPEC(?:IFICATION)?\s+WRITER\s+NOTE|EDITOR(?:'S)?\s+NOTE|NOTE\s+TO\s+SPECIFIER)\s*[:\-]",
    re.IGNORECASE,
)
_CONDITIONAL_MARKER_RE = re.compile(r"//---//|\[?//---//\]?")
_PLACEHOLDER_RE = re.compile(r"\[([^\]\n]{2,120})\]")

_SHALL_RE = re.compile(
    r"\b(?:shall(?:\s+not)?|must(?:\s+not)?|is\s+required\s+to|are\s+required\s+to|provide|furnish|submit)\b",
    re.IGNORECASE,
)
_IMPERATIVE_START_RE = re.compile(
    r"^\s*(?:[A-Za-z]\.|\d+\.)?\s*"
    r"(?:Design|Construct|Furnish|Install|Submit|Test|Label|Coordinate|Comply|Provide)\b"
    r"(?!\s+(?:standard|guide|criteria|manual|data|requirements?)\b)",
    re.IGNORECASE,
)
_SHOULD_RE = re.compile(r"\b(?:should(?:\s+not)?|recommended|preferred)\b", re.IGNORECASE)
_MAY_RE = re.compile(r"\b(?:may|optional(?:ly)?)\b", re.IGNORECASE)

_REF_CODE_LINE_RE = re.compile(
    r"^\s*(?:ANSI|IEEE|NEMA|NFPA|UL|ASTM|CSA|IEC|NETA|OSHA|ASCE|IBC)\s+[A-Z0-9\.\-/]+",
    re.IGNORECASE,
)
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\d{1,4}|\d{2}\s+\d{2}\s+\d{2}(?:\.\d+)?-\d+)\s*$",
    re.IGNORECASE,
)
_END_SECTION_RE = re.compile(r"^\s*END\s+OF\s+SECTION\b.*$", re.IGNORECASE)


def _normalize_edge_line(line: str) -> str:
    """Normalize a top/bottom edge line stripping page numbers for running header/footer detection."""
    s = normalize_text(line)
    # Replace trailing section-page numbers like '26 13 13-1' or 'Page 2' or digits
    s = re.sub(r"\b\d{2}\s+\d{2}\s+\d{2}(?:\.\d+)?-\d+\b", "<PG>", s)
    s = re.sub(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", "<PG>", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+\d{1,4}$", " <PG>", s)
    return s.strip().lower()


def _detect_repeated_headers_footers(doc: DocumentIR) -> set[str]:
    """Identify normalized top/bottom edge lines repeated across >=2 pages."""
    if len(doc.pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for page in doc.pages:
        non_empty = [ln.strip() for ln in page.raw_text.splitlines() if ln.strip()]
        if not non_empty:
            continue
        edge_lines = non_empty[:2] + non_empty[-2:]
        seen_on_page: set[str] = set()
        for ln in edge_lines:
            norm = _normalize_edge_line(ln)
            if norm and len(norm) >= 4:
                seen_on_page.add(norm)
        for norm in seen_on_page:
            counts[norm] += 1
    return {norm for norm, cnt in counts.items() if cnt >= 2}


def classify_modality(text: str) -> Literal["shall", "should", "may", "informational"]:
    """Deterministic modality classifier based on mandatory, imperative, and advisory keywords."""
    if _SHALL_RE.search(text) or _IMPERATIVE_START_RE.match(text):
        return "shall"
    if _SHOULD_RE.search(text):
        return "should"
    if _MAY_RE.search(text):
        return "may"
    return "informational"


def find_unresolved_placeholders(text: str) -> list[str]:
    """Detect unresolved guide-spec bracketed choices like `[option A]` or `[____]`."""
    found: list[str] = []
    for m in _PLACEHOLDER_RE.finditer(text):
        inner = m.group(1).strip()
        if inner.isdigit():
            continue
        found.append(m.group(0))
    return found


def strip_editor_notes(raw_text: str) -> tuple[str, int]:
    """Remove UFGS/VA asterisk-fenced editor notes, SPEC WRITER NOTEs, and //---// markers."""
    lines = raw_text.splitlines()
    kept: list[str] = []
    in_asterisk_note = False
    removed_notes = 0

    for line in lines:
        stripped = line.strip()
        if _ASTERISK_FENCE_RE.search(stripped):
            if stripped.count("*") >= 8 and len(stripped.replace("*", "").strip()) == 0:
                in_asterisk_note = not in_asterisk_note
                if in_asterisk_note:
                    removed_notes += 1
                continue
            if "NOTE" in stripped.upper():
                in_asterisk_note = True
                removed_notes += 1
                continue
        if in_asterisk_note:
            if not stripped or _ASTERISK_FENCE_RE.search(stripped):
                if _ASTERISK_FENCE_RE.search(stripped):
                    in_asterisk_note = False
            continue
        if _NOTE_PREFIX_RE.match(stripped):
            removed_notes += 1
            continue
        cleaned_line = _CONDITIONAL_MARKER_RE.sub("", line)
        kept.append(cleaned_line)

    return "\n".join(kept), removed_notes


def parse_spec(doc: DocumentIR) -> tuple[list[SpecParagraph], list[str]]:
    """Parse a specification DocumentIR into structured CSI SpecParagraph items."""
    paragraphs: list[SpecParagraph] = []
    warnings: list[str] = list(doc.warnings)
    repeated_edges = _detect_repeated_headers_footers(doc)

    current_part: Optional[str] = None
    current_article: Optional[str] = None
    current_sub: Optional[str] = None
    in_references_section = False
    total_notes_stripped = 0
    total_headers_filtered = 0
    para_counter = 0

    buf_lines: list[str] = []
    buf_page: int = 1
    buf_section: str = "GENERAL"

    def flush_buffer() -> None:
        nonlocal buf_lines, para_counter
        if not buf_lines:
            return
        joined = normalize_text(" ".join(buf_lines))
        buf_lines = []
        if len(joined) < 12:
            return
        is_ref = in_references_section and (
            bool(_REF_CODE_LINE_RE.search(joined)) or not (_SHALL_RE.search(joined) or _IMPERATIVE_START_RE.match(joined))
        )
        placeholders = find_unresolved_placeholders(joined)
        modality = classify_modality(joined)
        para_counter += 1
        paragraphs.append(
            SpecParagraph(
                paragraph_id=f"P-{para_counter:04d}",
                section_path=buf_section,
                part=current_part,
                page=buf_page,
                text=joined,
                modality=modality,
                has_unresolved_placeholder=bool(placeholders),
                placeholders=placeholders,
                is_reference_list=is_ref,
            )
        )

    for page in doc.pages:
        cleaned_raw, notes_n = strip_editor_notes(page.raw_text)
        total_notes_stripped += notes_n

        for raw_line in cleaned_raw.splitlines():
            line = raw_line.strip()
            if not line:
                flush_buffer()
                continue

            if (
                _PAGE_NUMBER_LINE_RE.match(line)
                or _END_SECTION_RE.match(line)
                or (repeated_edges and _normalize_edge_line(line) in repeated_edges)
            ):
                total_headers_filtered += 1
                flush_buffer()
                continue

            part_m = _PART_RE.match(line)
            if part_m:
                flush_buffer()
                current_part = normalize_text(part_m.group(1)).upper()
                current_article = None
                current_sub = None
                in_references_section = False
                buf_section = current_part
                continue

            art_m = _ARTICLE_RE.match(line)
            if art_m:
                flush_buffer()
                art_num, rest = art_m.group(1), art_m.group(2)
                current_article = art_num
                current_sub = None
                in_references_section = bool(
                    re.search(r"\b(?:REFERENCES|APPLICABLE\s+PUBLICATIONS|STANDARDS)\b", rest, re.IGNORECASE)
                )
                buf_section = f"{current_part} > {art_num}" if current_part else art_num
                buf_page = page.page_number
                if not in_references_section:
                    buf_lines.append(line)
                continue

            sub_m = _SUBPARA_RE.match(line)
            if sub_m:
                flush_buffer()
                current_sub = sub_m.group(1)
                parts = [p for p in (current_part, current_article, current_sub) if p]
                buf_section = " > ".join(parts) if parts else "GENERAL"
                buf_page = page.page_number
                buf_lines.append(line)
                continue

            if not buf_lines:
                buf_page = page.page_number
                parts = [p for p in (current_part, current_article, current_sub) if p]
                buf_section = " > ".join(parts) if parts else "GENERAL"
            buf_lines.append(line)

        flush_buffer()

    if total_notes_stripped:
        warnings.append(f"Stripped {total_notes_stripped} guide-spec editor note line/block(s).")
    if total_headers_filtered:
        warnings.append(f"Filtered {total_headers_filtered} repeated running header/footer/page-number line(s).")

    unresolved_count = sum(1 for p in paragraphs if p.has_unresolved_placeholder)
    if unresolved_count:
        warnings.append(
            f"Detected {unresolved_count} paragraph(s) with unresolved bracketed placeholders [...]; flagged for human review."
        )

    return paragraphs, warnings
