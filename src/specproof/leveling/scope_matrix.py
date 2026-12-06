"""Bid x scope-item normalization matrix with quote verification and silence detection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
from typing import Any, Optional

from specproof.compliance.absence import (
    _COMMON_SINGLE_WORDS,
    _collect_doc_frequency_context,
    _has_boundary_match,
)
from specproof.compliance.verifier import verify_quote_on_page
from specproof.ingest.loaders import normalize_text
from specproof.ingest.spec_parser import _normalize_edge_line
from specproof.llm.client import LLMClient, LLMError
from specproof.retrieval.hybrid import HybridRetriever
from specproof.schemas import (
    Chunk,
    Citation,
    DocumentIR,
    ScopeCell,
    ScopeClassificationLLMOutput,
    ScopeState,
)


_GENERIC_SCOPE_WORDS = _COMMON_SINGLE_WORDS | {
    "interface", "controls", "testing", "delivery", "terms", "package", "support",
    "service", "services", "documentation", "settings", "protection", "special",
    "certification", "certifications", "place", "site", "owner", "operator",
    "drawings", "engineering", "revenue", "power", "field", "factory", "assembly",
    "labeling", "design", "acceptance",
}


def _build_scope_absence_inputs(item: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Build (phrases, strong_single_hints, terms) from scope item label and evidence_hints."""
    phrases: list[str] = []
    strong_hints: list[str] = []
    terms: list[str] = []

    raw_hints = list(item.get("evidence_hints") or [])
    for h in raw_hints:
        cleaned = re.sub(r"\s+", " ", str(h).strip().lower()).replace("-", " ")
        words = cleaned.split()
        if len(words) >= 2:
            if cleaned not in phrases:
                phrases.append(cleaned)
        elif len(cleaned) >= 2 and cleaned not in _COMMON_SINGLE_WORDS:
            if cleaned not in terms:
                terms.append(cleaned)
            if len(cleaned) >= 4 and cleaned not in _GENERIC_SCOPE_WORDS and cleaned not in strong_hints:
                strong_hints.append(cleaned)

    for tok in re.findall(r"[a-z0-9][a-z0-9\-]*", str(item.get("label", "")).lower()):
        t = tok.strip(".,;:()\"'")
        if len(t) >= 2 and t not in _GENERIC_SCOPE_WORDS:
            if t not in terms:
                terms.append(t)

    return phrases, strong_hints, terms


def scan_scope_cell_for_absence(
    item: dict[str, Any],
    all_chunks: list[Chunk],
    retrieved_chunks: list[Chunk],
    bid_doc: Optional[DocumentIR] = None,
    max_hits: int = 3,
    max_page_df_ratio: float = 0.30,
) -> tuple[list[Chunk], list[Chunk], list[int], list[str], str]:
    """Scan WHOLE bid (retrieved + unretrieved) for distinguishing scope hint terms/phrases after header/footer & >30% DF filters.

    Returns (unretrieved_hit_chunks, all_hit_chunks, all_hit_pages, searched_terms, best_matching_sentence).
    """
    phrases, strong_hints, terms = _build_scope_absence_inputs(item)
    page_texts, repeated_edges = _collect_doc_frequency_context(all_chunks, bid_doc)
    total_pages = len(page_texts)

    def _is_filtered(cand: str) -> bool:
        if repeated_edges and any(_has_boundary_match(cand, edge) for edge in repeated_edges):
            return True
        if total_pages >= 2:
            df = sum(1 for txt in page_texts.values() if _has_boundary_match(cand, txt))
            if df >= 2 and (df / total_pages) > max_page_df_ratio:
                return True
        return False

    f_phrases = [p for p in phrases if not _is_filtered(p)]
    f_strong = [s for s in strong_hints if not _is_filtered(s)]
    f_terms = [t for t in terms if not _is_filtered(t)]
    searched = list(dict.fromkeys(f_phrases + f_terms))

    retrieved_ids = {c.chunk_id for c in retrieved_chunks}
    unretrieved_hits: list[tuple[int, Chunk]] = []
    all_hits: list[tuple[int, str, Chunk]] = []

    for ch in all_chunks:
        lines = ch.text.splitlines()
        if repeated_edges:
            lines = [
                ln for ln in lines if _normalize_edge_line(ln).replace("-", " ") not in repeated_edges
            ]
        sentences = [
            seg.strip()
            for ln in lines
            for seg in re.split(r"(?<=[.;])\s+", ln)
            if seg.strip()
        ]
        best_sent = ""
        best_sent_score = 0
        for sent in sentences:
            norm_sent = sent.lower().replace("-", " ")
            phrase_hits = sum(1 for ph in f_phrases if _has_boundary_match(ph, norm_sent))
            strong_hits = sum(1 for sh in f_strong if _has_boundary_match(sh, norm_sent))
            term_hits = sum(1 for t in f_terms if _has_boundary_match(t, norm_sent))
            if phrase_hits >= 1 or strong_hits >= 1 or term_hits >= 2:
                sc = phrase_hits * 3 + strong_hits * 2 + term_hits
                if sc > best_sent_score:
                    best_sent_score = sc
                    best_sent = normalize_text(sent)

        if best_sent_score > 0:
            all_hits.append((best_sent_score, best_sent, ch))
            if ch.chunk_id not in retrieved_ids:
                unretrieved_hits.append((best_sent_score, ch))

    unretrieved_hits.sort(key=lambda x: x[0], reverse=True)
    all_hits.sort(key=lambda x: x[0], reverse=True)
    best_sentence = all_hits[0][1] if all_hits else ""
    return (
        [ch for _, ch in unretrieved_hits[:max_hits]],
        [ch for _, _, ch in all_hits[:max_hits]],
        sorted({ch.page for _, _, ch in all_hits}),
        searched,
        best_sentence,
    )


def _norm_quote_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def _verified_quotes_near_identical(cell_a: ScopeCell, cell_b: ScopeCell) -> bool:
    """Flag ONLY when both cells have verified quotes whose normalized texts match or one contains the other."""
    if not cell_a.citations or not cell_b.citations:
        return False
    qa = _norm_quote_text(" ".join(c.quote for c in cell_a.citations if c.quote))
    qb = _norm_quote_text(" ".join(c.quote for c in cell_b.citations if c.quote))
    if not qa or not qb:
        return False
    if qa == qb:
        return True
    return (len(qa) >= 12 and qa in qb) or (len(qb) >= 12 and qb in qa)


def _verify_scope_output(
    out: ScopeClassificationLLMOutput,
    doc: DocumentIR,
    target_chunks: list[Chunk],
) -> tuple[ScopeState, str, list[Citation], float]:
    state = out.state
    note = out.note.strip()
    citations: list[Citation] = []
    conf = out.self_confidence

    if state != ScopeState.not_stated:
        quote = (out.quote or "").strip()
        page_map = {p.page_number: p for p in doc.pages}
        chunk_map = {c.chunk_id: c for c in target_chunks}
        check_chunks = (
            [chunk_map[out.chunk_id]] if out.chunk_id and out.chunk_id in chunk_map else target_chunks
        )
        for ch in check_chunks:
            p = page_map.get(ch.page)
            if not p or not quote:
                continue
            ok, ratio = verify_quote_on_page(quote, p)
            if ok:
                citations.append(
                    Citation(
                        doc_id=doc.doc_id,
                        doc_name=doc.doc_name,
                        page=p.page_number,
                        quote=normalize_text(quote),
                        chunk_id=ch.chunk_id,
                        verified=True,
                        match_ratio=ratio,
                    )
                )
                break
        if not citations:
            state = ScopeState.not_stated
            note = f"Searched; claimed quote unverified -> treated as not_stated. ({note})"
            conf = min(conf, 0.45)

    return state, note, citations, conf


def _classify_single_scope_cell(
    item: dict[str, Any],
    bid_id: str,
    doc: DocumentIR,
    retriever: HybridRetriever,
    llm: LLMClient,
    top_k: int,
) -> ScopeCell:
    item_id = item["id"]
    item_label = item["label"]
    query = item.get("query") or item_label

    ret = retriever.search(query=query, top_k=top_k)
    chunks_text = "\n\n---\n\n".join(
        f"[{ch.chunk_id} | Page {ch.page}]\n{ch.raw_text}" for ch in ret.chunks
    )

    try:
        out = llm.chat_json(
            "scope_classification",
            {"scope_item": f"{item_label} (source: {item['source']})", "chunks": chunks_text},
            ScopeClassificationLLMOutput,
            max_tokens=384,
        )
    except LLMError as exc:
        return ScopeCell(
            scope_item_id=item_id,
            bid_id=bid_id,
            state=ScopeState.not_stated,
            note=f"Searched; LLM error ({exc}) prevented classification.",
            citations=[],
            confidence=0.2,
        )

    state, note, citations, conf = _verify_scope_output(out, doc, ret.chunks)
    reasons: list[str] = []
    abs_checked = False
    abs_terms: list[str] = []

    # Absence / hint-term scan over the WHOLE bid (retrieved + unretrieved) before finalizing as not_stated
    if state == ScopeState.not_stated:
        unret_chunks, all_hit_chunks, hit_pages, searched_terms, match_sent = scan_scope_cell_for_absence(
            item=item,
            all_chunks=retriever.chunks,
            retrieved_chunks=ret.chunks,
            bid_doc=doc,
            max_hits=3,
        )
        abs_checked = True
        abs_terms = searched_terms
        if unret_chunks:
            abs_txt = "\n\n---\n\n".join(
                f"[{ch.chunk_id} | Page {ch.page}]\n{ch.raw_text}" for ch in unret_chunks
            )
            try:
                abs_out = llm.chat_json(
                    "scope_classification",
                    {"scope_item": f"{item_label} (source: {item['source']})", "chunks": abs_txt},
                    ScopeClassificationLLMOutput,
                    max_tokens=384,
                )
                a_state, a_note, a_cits, a_conf = _verify_scope_output(abs_out, doc, unret_chunks)
            except LLMError:
                a_state, a_note, a_cits, a_conf = ScopeState.not_stated, note, [], conf

            if a_state != ScopeState.not_stated and a_cits:
                state, note, citations, conf = a_state, a_note, a_cits, a_conf
            else:
                state = ScopeState.needs_human_review
                reasons.append("possible_retrieval_miss")
                reasons.append("hint_terms_present")
                sent_part = f" matching sentence: \"{match_sent}\"" if match_sent else ""
                note = (
                    f"Possible retrieval miss / hint terms present on page(s) {hit_pages};{sent_part} "
                    f"re-judge was unclear. ({a_note or note})"
                )
                conf = min(conf, 0.5)
        elif all_hit_chunks:
            state = ScopeState.needs_human_review
            reasons.append("hint_terms_present")
            sent_part = f" matching sentence: \"{match_sent}\"" if match_sent else ""
            note = (
                f"Hint terms present on page(s) {hit_pages};{sent_part} "
                f"requires human review. ({note})"
            )
            conf = min(conf, 0.5)

    if state == ScopeState.not_stated and not note:
        note = "Searched supplier bid; not stated."

    return ScopeCell(
        scope_item_id=item_id,
        bid_id=bid_id,
        state=state,
        note=note,
        citations=citations,
        confidence=round(max(0.05, min(0.99, conf)), 4),
        review_reasons=reasons,
        absence_checked=abs_checked,
        absence_search_terms=abs_terms,
    )


def classify_scope_matrix(
    scope_items: list[dict],
    bid_docs: dict[str, DocumentIR],
    retrievers: dict[str, HybridRetriever],
    llm: LLMClient,
    top_k: int = 5,
    concurrency: int = 1,
) -> tuple[list[ScopeCell], list[str]]:
    """Classify each (bid x scope_item) cell with absence check and verified-quote near-identity check."""
    bid_order = list(bid_docs.keys())
    grid_results: dict[tuple[str, str], ScopeCell] = {}

    if concurrency > 1 and len(scope_items) * len(bid_order) > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = {
                (item["id"], bid_id): pool.submit(
                    _classify_single_scope_cell,
                    item,
                    bid_id,
                    bid_docs[bid_id],
                    retrievers[bid_id],
                    llm,
                    top_k,
                )
                for item in scope_items
                for bid_id in bid_order
            }
            for key, fut in futs.items():
                grid_results[key] = fut.result()
    else:
        for item in scope_items:
            for bid_id in bid_order:
                grid_results[(item["id"], bid_id)] = _classify_single_scope_cell(
                    item, bid_id, bid_docs[bid_id], retrievers[bid_id], llm, top_k
                )

    cells: list[ScopeCell] = []
    matrix_warnings: list[str] = []

    for item in scope_items:
        item_id = item["id"]
        item_label = item["label"]
        row_cells = {bid_id: grid_results[(item_id, bid_id)] for bid_id in bid_order}
        for bid_id in bid_order:
            cells.append(row_cells[bid_id])

        # Flag inconsistent ONLY when both cells carry verified quotes that are textually near-identical yet states differ
        orig_snapshot = {b: (row_cells[b].state, row_cells[b].note or "") for b in bid_order}
        inconsistent_peers: dict[str, list[str]] = {}
        for i in range(len(bid_order)):
            for j in range(i + 1, len(bid_order)):
                ba, bb = bid_order[i], bid_order[j]
                sa = orig_snapshot[ba][0]
                sb = orig_snapshot[bb][0]
                if sa == sb or ScopeState.needs_human_review in (sa, sb):
                    continue
                if _verified_quotes_near_identical(row_cells[ba], row_cells[bb]):
                    inconsistent_peers.setdefault(ba, []).append(f"{bb}={sb.value}")
                    inconsistent_peers.setdefault(bb, []).append(f"{ba}={sa.value}")

        for bid_id, peers in inconsistent_peers.items():
            c_obj = row_cells[bid_id]
            orig_st, orig_note = orig_snapshot[bid_id]
            c_obj.state = ScopeState.needs_human_review
            if "inconsistent_classification" not in c_obj.review_reasons:
                c_obj.review_reasons.append("inconsistent_classification")
            c_obj.note = (
                f"Inconsistent classification ({orig_st.value} vs {', '.join(peers)}) "
                f"on near-identical verified quotes. ({orig_note})"
            )
            c_obj.confidence = min(c_obj.confidence, 0.5)

        if inconsistent_peers:
            matrix_warnings.append(
                f"Inconsistent scope classification on '{item_label}' across bids {sorted(inconsistent_peers.keys())}; flagged for human review."
            )

        if len(bid_docs) >= 2 and all(row_cells[b].state == ScopeState.not_stated for b in bid_order):
            if str(item.get("source", "")).startswith("spec"):
                matrix_warnings.append(
                    f"All bids silent on spec item '{item_label}'; confirm whether spec requirement was missed by bidders."
                )

    return cells, matrix_warnings

