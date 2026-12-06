"""Page-aware, column/block-aware chunking with separate header-preserving table chunks."""

from __future__ import annotations

import re
from typing import Optional

from specproof.ingest.loaders import normalize_text
from specproof.schemas import Chunk, DocumentIR, TableIR

_SECTION_RE = re.compile(
    r"^\s*((?:PART\s+\d+|SECTION\s+[\d\s\.]+|\d+\.\d+(?:\.\d+)?)\b[^\n]{0,80})",
    re.IGNORECASE,
)


def _detect_section_heading(line: str) -> Optional[str]:
    m = _SECTION_RE.match(line.strip())
    if not m:
        return None
    return normalize_text(m.group(1))[:80]


def _chunk_table(table: TableIR, doc: DocumentIR, max_rows: int = 20) -> list[Chunk]:
    """Emit one or more table chunks repeating the header row for every slice."""
    if not table.rows:
        return [
            Chunk(
                chunk_id=f"{doc.doc_id}:{table.page}:{table.table_id}",
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                page=table.page,
                section_path=None,
                is_table=True,
                text=table.markdown,
                raw_text=table.markdown,
            )
        ]

    chunks: list[Chunk] = []
    width = len(table.headers)
    header_line = "| " + " | ".join(table.headers) + " |"
    sep_line = "| " + " | ".join(["---"] * width) + " |"
    for start in range(0, len(table.rows), max_rows):
        slice_rows = table.rows[start : start + max_rows]
        lines = [header_line, sep_line] + ["| " + " | ".join(r) + " |" for r in slice_rows]
        md = "\n".join(lines)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{table.page}:{table.table_id}:r{start}",
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                page=table.page,
                section_path=None,
                is_table=True,
                text=normalize_text(md),
                raw_text=md,
            )
        )
    return chunks


def _split_oversized_block(text: str, target_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if len(words) <= int(target_words * 1.4):
        return [text]
    step = max(1, target_words - overlap_words)
    slices: list[str] = []
    for start in range(0, len(words), step):
        win = words[start : start + target_words]
        if not win:
            break
        slices.append(" ".join(win))
        if start + target_words >= len(words):
            break
    return slices


def chunk_document(
    doc: DocumentIR,
    target_words: int = 220,
    overlap_words: int = 40,
) -> list[Chunk]:
    """Create page-aware, block-respecting chunks (~150-300 words) plus table chunks."""
    chunks: list[Chunk] = []
    current_section: Optional[str] = None

    for page in doc.pages:
        chunk_idx = 0

        if page.blocks and len(page.blocks) > 1:
            # Block/paragraph-level chunking: never interleave adjacent columns or merge unrelated blocks mid-sentence
            cur_blocks: list[str] = []
            cur_words = 0
            cur_section: Optional[str] = current_section
            prev_x0: Optional[float] = None
            last_short_block: Optional[str] = None

            def flush_blocks() -> None:
                nonlocal cur_blocks, cur_words, chunk_idx
                if not cur_blocks:
                    return
                raw_slice = "\n".join(cur_blocks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}:{page.page_number}:{chunk_idx}",
                        doc_id=doc.doc_id,
                        doc_name=doc.doc_name,
                        page=page.page_number,
                        section_path=cur_section,
                        is_table=False,
                        text=normalize_text(raw_slice),
                        raw_text=raw_slice,
                    )
                )
                chunk_idx += 1
                cur_blocks = []
                cur_words = 0

            for blk in page.blocks:
                blk_clean = normalize_text(blk.text)
                if not blk_clean:
                    continue
                for line in blk.text.splitlines():
                    heading = _detect_section_heading(line)
                    if heading:
                        current_section = heading
                        if not cur_blocks:
                            cur_section = heading

                blk_x0 = blk.bbox[0] if blk.bbox and len(blk.bbox) >= 1 else None
                col_jumped = (
                    prev_x0 is not None
                    and blk_x0 is not None
                    and abs(blk_x0 - prev_x0) > 100.0
                )
                if col_jumped and cur_words >= 40:
                    flush_blocks()
                    last_short_block = None

                for sub_txt in _split_oversized_block(blk_clean, target_words, overlap_words):
                    w_cnt = len(sub_txt.split())
                    if cur_words > 0 and cur_words + w_cnt > target_words:
                        flush_blocks()
                        if last_short_block and not col_jumped and len(last_short_block.split()) <= 60:
                            cur_blocks.append(last_short_block)
                            cur_words += len(last_short_block.split())
                    cur_blocks.append(sub_txt)
                    cur_words += w_cnt
                    last_short_block = sub_txt

                prev_x0 = blk_x0

            flush_blocks()
        else:
            # Fallback word-window chunking for TXT / single-block pages
            lines = page.raw_text.splitlines()
            word_entries: list[tuple[str, Optional[str]]] = []
            for line in lines:
                heading = _detect_section_heading(line)
                if heading:
                    current_section = heading
                for w in line.split():
                    word_entries.append((w, current_section))

            if word_entries:
                step = max(1, target_words - overlap_words)
                for start in range(0, len(word_entries), step):
                    window = word_entries[start : start + target_words]
                    if not window:
                        break
                    raw_slice = " ".join(w for w, _ in window)
                    sec = window[0][1] or current_section
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.doc_id}:{page.page_number}:{chunk_idx}",
                            doc_id=doc.doc_id,
                            doc_name=doc.doc_name,
                            page=page.page_number,
                            section_path=sec,
                            is_table=False,
                            text=normalize_text(raw_slice),
                            raw_text=raw_slice,
                        )
                    )
                    chunk_idx += 1
                    if start + target_words >= len(word_entries):
                        break

        for table in page.tables:
            t_chunks = _chunk_table(table, doc)
            for tc in t_chunks:
                tc.chunk_id = f"{doc.doc_id}:{page.page_number}:{chunk_idx}"
                tc.section_path = current_section
                chunks.append(tc)
                chunk_idx += 1

    return chunks
