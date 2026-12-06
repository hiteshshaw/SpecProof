"""Document loaders for PDF, DOCX, and TXT into normalized DocumentIR."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

from specproof.schemas import DocumentIR, PageIR, TableIR, TextBlock


def normalize_text(text: str) -> str:
    """De-hyphenate line-break hyphens and collapse whitespace for quote verification."""
    if not text:
        return ""
    # Rejoin words split across line breaks with a hyphen
    cleaned = re.sub(r"([A-Za-z0-9])-\s*\r?\n\s*([A-Za-z0-9])", r"\1\2", text)
    # Replace remaining line breaks / tabs / repeated spaces with a single space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_low_text_quality(text: str) -> bool:
    """Heuristic check for scanned, blank, or garbled PDF pages."""
    stripped = re.sub(r"\s+", "", text)
    if len(stripped) < 40:
        return True
    non_alnum = sum(1 for ch in stripped if not ch.isalnum() and ch not in ".,;:-/()%$+#&")
    return (non_alnum / max(1, len(stripped))) > 0.45


def _table_to_markdown(rows: list[list[str]]) -> tuple[list[str], list[list[str]], str]:
    """Convert raw extracted table cells into headers, body rows, and GitHub markdown."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [normalize_text(cell or "") for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    if not cleaned_rows:
        return [], [], ""
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    headers = padded[0]
    body = padded[1:]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    return headers, body, "\n".join(lines)


def _try_ocr_pdf_page(fitz_page: object) -> Optional[str]:
    """Attempt optional pytesseract OCR on a rendered page image; return None if unavailable."""
    try:
        import pytesseract  # type: ignore
        from PIL import Image
        import io

        pix = fitz_page.get_pixmap(dpi=200)  # type: ignore[attr-defined]
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)
        return text if text and text.strip() else None
    except Exception:
        return None


def _order_blocks_column_aware(
    raw_blocks: list[tuple],
    page_width: float,
    page_height: float,
) -> list[tuple]:
    """Order PyMuPDF text blocks respecting multi-column gutters and full-width banners."""
    text_blocks = [b for b in raw_blocks if len(b) > 6 and b[6] == 0 and (b[4] or "").strip()]
    if len(text_blocks) <= 1 or page_width <= 0 or page_height <= 0:
        return text_blocks

    header_y = page_height * 0.085
    footer_y = page_height * 0.94

    headers = [b for b in text_blocks if b[3] <= header_y]
    footers = [b for b in text_blocks if b[1] >= footer_y and b not in headers]
    body = [b for b in text_blocks if b not in headers and b not in footers]

    headers.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
    footers.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

    def order_column_band(band: list[tuple]) -> list[tuple]:
        if len(band) <= 1:
            return sorted(band, key=lambda b: (round(b[1], 1), round(b[0], 1)))

        # Cluster narrow blocks by overlapping X-intervals to detect column gutters
        intervals = sorted(
            [(float(b[0]) + 2.0, max(float(b[0]) + 3.0, float(b[2]) - 2.0), i) for i, b in enumerate(band)],
            key=lambda it: it[0],
        )
        col_groups: list[list[int]] = []
        cur_end = -1e9
        for x0, x1, idx in intervals:
            if not col_groups or x0 > cur_end:
                col_groups.append([idx])
                cur_end = x1
            else:
                col_groups[-1].append(idx)
                cur_end = max(cur_end, x1)

        ordered: list[tuple] = []
        for grp in col_groups:
            grp_blocks = [band[i] for i in grp]
            grp_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
            ordered.extend(grp_blocks)
        return ordered

    # Partition body around full-width banners (width > 55% of page width)
    banners = sorted(
        [b for b in body if (b[2] - b[0]) > page_width * 0.55],
        key=lambda b: round(b[1], 1),
    )
    if not banners:
        return headers + order_column_band(body) + footers

    result = list(headers)
    remaining = [b for b in body if b not in banners]
    for ban in banners:
        above = [b for b in remaining if b[3] <= ban[1] + 4.0]
        remaining = [b for b in remaining if b not in above]
        result.extend(order_column_band(above))
        result.append(ban)
    result.extend(order_column_band(remaining))
    result.extend(footers)
    return result


def _load_pdf(path: Path, doc_id: str, enable_ocr_fallback: bool = True) -> DocumentIR:
    import fitz  # PyMuPDF
    import pdfplumber

    pages: list[PageIR] = []
    warnings: list[str] = []

    fitz_doc = fitz.open(str(path))
    try:
        with pdfplumber.open(str(path)) as plumber_doc:
            for idx in range(len(fitz_doc)):
                page_num = idx + 1
                fpage = fitz_doc[idx]
                ordered_raw_blocks = _order_blocks_column_aware(
                    fpage.get_text("blocks") or [],
                    page_width=float(fpage.rect.width),
                    page_height=float(fpage.rect.height),
                )

                blocks: list[TextBlock] = []
                block_texts: list[str] = []
                for b_idx, blk in enumerate(ordered_raw_blocks):
                    b_text = (blk[4] if len(blk) > 4 else "") or ""
                    cleaned_blk = b_text.strip()
                    if cleaned_blk:
                        blocks.append(
                            TextBlock(
                                block_id=f"{doc_id}:{page_num}:b{b_idx}",
                                text=cleaned_blk,
                                bbox=[float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])],
                            )
                        )
                        block_texts.append(cleaned_blk)

                raw_text = "\n\n".join(block_texts) if block_texts else (fpage.get_text("text", sort=True) or "")

                tables: list[TableIR] = []
                if idx < len(plumber_doc.pages):
                    p_page = plumber_doc.pages[idx]
                    for t_idx, raw_table in enumerate(p_page.extract_tables() or []):
                        headers, body, md = _table_to_markdown(raw_table)
                        if md:
                            tables.append(
                                TableIR(
                                    table_id=f"{doc_id}:{page_num}:t{t_idx}",
                                    page=page_num,
                                    headers=headers,
                                    rows=body,
                                    markdown=md,
                                )
                            )

                # Combine table markdown into raw_text if raw_text missed table structure
                low_q = _is_low_text_quality(raw_text)
                ocr_used = False
                if low_q and enable_ocr_fallback:
                    ocr_text = _try_ocr_pdf_page(fpage)
                    if ocr_text and not _is_low_text_quality(ocr_text):
                        raw_text = ocr_text
                        ocr_used = True
                        warnings.append(
                            f"Page {page_num} had near-empty text; OCR fallback used (treated as low-confidence)."
                        )
                    else:
                        warnings.append(f"Page {page_num} flagged as low_text_quality.")
                elif low_q:
                    warnings.append(f"Page {page_num} flagged as low_text_quality.")

                norm = normalize_text(raw_text)
                if tables:
                    table_text = "\n".join(t.markdown for t in tables)
                    norm = normalize_text(raw_text + "\n" + table_text)

                pages.append(
                    PageIR(
                        page_number=page_num,
                        raw_text=raw_text,
                        normalized_text=norm,
                        blocks=blocks,
                        tables=tables,
                        low_text_quality=low_q,
                        ocr_used=ocr_used,
                    )
                )
    finally:
        fitz_doc.close()

    return DocumentIR(
        doc_id=doc_id,
        doc_name=path.name,
        source_path=str(path),
        file_type="pdf",
        pages=pages,
        warnings=warnings,
    )


def _load_docx(path: Path, doc_id: str, words_per_pseudo_page: int = 350) -> DocumentIR:
    from docx import Document

    doc = Document(str(path))
    warnings = [
        "DOCX format has no fixed layout pages; synthetic section-based pseudo-pages assigned."
    ]
    pages: list[PageIR] = []
    cur_lines: list[str] = []
    cur_tables: list[TableIR] = []
    cur_words = 0
    page_num = 1

    def flush_page() -> None:
        nonlocal cur_lines, cur_tables, cur_words, page_num
        if not cur_lines and not cur_tables:
            return
        raw_text = "\n".join(cur_lines)
        table_md = "\n".join(t.markdown for t in cur_tables)
        norm = normalize_text(raw_text + ("\n" + table_md if table_md else ""))
        pages.append(
            PageIR(
                page_number=page_num,
                raw_text=raw_text,
                normalized_text=norm,
                blocks=[
                    TextBlock(block_id=f"{doc_id}:{page_num}:b0", text=raw_text)
                ]
                if raw_text.strip()
                else [],
                tables=cur_tables,
                low_text_quality=False,
                ocr_used=False,
            )
        )
        page_num += 1
        cur_lines = []
        cur_tables = []
        cur_words = 0

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if ("heading" in style_name or text.startswith("PART ")) and cur_words >= 120:
            flush_page()
        cur_lines.append(text)
        cur_words += len(text.split())
        if cur_words >= words_per_pseudo_page:
            flush_page()

    for t_idx, tbl in enumerate(doc.tables):
        rows = [[cell.text for cell in row.cells] for row in tbl.rows]
        headers, body, md = _table_to_markdown(rows)
        if md:
            cur_tables.append(
                TableIR(
                    table_id=f"{doc_id}:{page_num}:t{t_idx}",
                    page=page_num,
                    headers=headers,
                    rows=body,
                    markdown=md,
                )
            )
    flush_page()

    if not pages:
        pages.append(
            PageIR(
                page_number=1,
                raw_text="",
                normalized_text="",
                low_text_quality=True,
            )
        )

    return DocumentIR(
        doc_id=doc_id,
        doc_name=path.name,
        source_path=str(path),
        file_type="docx",
        pages=pages,
        warnings=warnings,
    )


def _load_txt(path: Path, doc_id: str, words_per_pseudo_page: int = 400) -> DocumentIR:
    raw = path.read_text(encoding="utf-8", errors="replace")
    warnings: list[str] = []
    if "\f" in raw:
        segments = raw.split("\f")
    else:
        lines = raw.splitlines()
        segments = []
        buf: list[str] = []
        wc = 0
        for line in lines:
            buf.append(line)
            wc += len(line.split())
            if wc >= words_per_pseudo_page:
                segments.append("\n".join(buf))
                buf = []
                wc = 0
        if buf:
            segments.append("\n".join(buf))
        if len(segments) > 1:
            warnings.append("Plain text input split into synthetic pseudo-pages by word count.")

    pages: list[PageIR] = []
    for idx, seg in enumerate(segments, start=1):
        norm = normalize_text(seg)
        pages.append(
            PageIR(
                page_number=idx,
                raw_text=seg,
                normalized_text=norm,
                blocks=[TextBlock(block_id=f"{doc_id}:{idx}:b0", text=seg.strip())]
                if seg.strip()
                else [],
                low_text_quality=_is_low_text_quality(seg),
            )
        )
    if not pages:
        pages.append(PageIR(page_number=1, raw_text="", normalized_text="", low_text_quality=True))

    return DocumentIR(
        doc_id=doc_id,
        doc_name=path.name,
        source_path=str(path),
        file_type="txt",
        pages=pages,
        warnings=warnings,
    )


def load_document(path: str | Path, enable_ocr_fallback: bool = True) -> DocumentIR:
    """Load a PDF, DOCX, or TXT/MD file into a normalized DocumentIR."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Document not found: {p}")

    raw_bytes = p.read_bytes()
    doc_id = hashlib.sha256(raw_bytes).hexdigest()[:16]
    ext = p.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(p, doc_id, enable_ocr_fallback=enable_ocr_fallback)
    if ext == ".docx":
        return _load_docx(p, doc_id)
    if ext in (".txt", ".md"):
        return _load_txt(p, doc_id)
    raise ValueError(f"Unsupported file extension '{ext}' for {p.name}; expected .pdf, .docx, or .txt")

