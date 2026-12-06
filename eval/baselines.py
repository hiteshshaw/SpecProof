"""Plain-LLM and Naive-RAG compliance baselines for evaluation comparison (Section 14.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from specproof.compliance.verifier import verify_quote_on_page
from specproof.ingest.chunker import chunk_document
from specproof.ingest.loaders import load_document
from specproof.llm.client import LLMClient, LLMError
from specproof.retrieval.bm25 import BM25Index
from specproof.schemas import JudgeLLMOutput


class _PlainBatchItem(BaseModel):
    id: str
    status: str
    quote: str = ""
    page: int = 1
    confidence: float = 0.8


class _PlainBatchOut(BaseModel):
    items: list[_PlainBatchItem] = []


def run_plain_llm_baseline(
    spec_path: Path,
    supplier_path: Path,
    conditions: list[dict[str, Any]],
    llm: LLMClient,
) -> list[dict[str, Any]]:
    """Baseline 1: Dump truncated supplier document into a single prompt without verification."""
    sup_doc = load_document(supplier_path)
    full_text = "\n\n".join(
        f"[Page {p.page_number}]\n{p.raw_text}" for p in sup_doc.pages
    )[:12000]
    page_map = {p.page_number: p for p in sup_doc.pages}

    results: list[dict[str, Any]] = []
    # Evaluate each condition in one prompt per doc or individually via judge prompt on whole doc
    for cond in conditions:
        try:
            out = llm.chat_json(
                "judge",
                {
                    "condition_json": cond["query"],
                    "numeric_result_json": "null",
                    "chunks_with_ids_and_pages": full_text,
                },
                JudgeLLMOutput,
                max_tokens=384,
            )
            pred_status = out.status.value
            quote = out.quote or ""
            conf = float(out.self_confidence)
        except LLMError:
            pred_status = "needs_human_review"
            quote = ""
            conf = 0.0

        verified = False
        cited_pages: list[int] = []
        if quote.strip():
            for pg_num, pg in page_map.items():
                ok, _ = verify_quote_on_page(quote, pg)
                if ok:
                    verified = True
                    cited_pages.append(pg_num)
                    break

        results.append(
            {
                "id": cond["id"],
                "expected_status": cond["expected_status"],
                "acceptable_statuses": cond.get("acceptable_statuses", []),
                "label_source": cond.get("label_source", "pre_run"),
                "predicted_status": pred_status,
                "confidence": conf,
                "total_citations": 1 if quote.strip() else 0,
                "verified_citations": 1 if verified else 0,
                "cited_pages": cited_pages,
                "expected_pages": cond.get("expected_pages", []),
            }
        )
    return results


def run_naive_rag_baseline(
    spec_path: Path,
    supplier_path: Path,
    conditions: list[dict[str, Any]],
    llm: LLMClient,
) -> list[dict[str, Any]]:
    """Baseline 2: BM25 top-3 retrieval + direct LLM judgment, NO verifier/numerics/calibration."""
    sup_doc = load_document(supplier_path)
    chunks = chunk_document(sup_doc)
    bm25 = BM25Index(chunks)
    page_map = {p.page_number: p for p in sup_doc.pages}

    results: list[dict[str, Any]] = []
    for cond in conditions:
        hits = bm25.search(cond["query"], top_k=3)
        top_chunks = [chunks[i] for i, _ in hits]
        ctx_text = "\n\n---\n\n".join(
            f"[{c.chunk_id} | Page {c.page}]\n{c.raw_text}" for c in top_chunks
        )
        try:
            out = llm.chat_json(
                "judge",
                {
                    "condition_json": cond["query"],
                    "numeric_result_json": "null",
                    "chunks_with_ids_and_pages": ctx_text,
                },
                JudgeLLMOutput,
                max_tokens=384,
            )
            pred_status = out.status.value
            quote = out.quote or ""
            conf = float(out.self_confidence)
        except LLMError:
            pred_status = "needs_human_review"
            quote = ""
            conf = 0.0

        verified = False
        cited_pages: list[int] = []
        if quote.strip():
            for pg_num, pg in page_map.items():
                ok, _ = verify_quote_on_page(quote, pg)
                if ok:
                    verified = True
                    cited_pages.append(pg_num)
                    break

        results.append(
            {
                "id": cond["id"],
                "expected_status": cond["expected_status"],
                "acceptable_statuses": cond.get("acceptable_statuses", []),
                "label_source": cond.get("label_source", "pre_run"),
                "predicted_status": pred_status,
                "confidence": conf,
                "total_citations": 1 if quote.strip() else 0,
                "verified_citations": 1 if verified else 0,
                "cited_pages": cited_pages,
                "expected_pages": cond.get("expected_pages", []),
            }
        )
    return results

