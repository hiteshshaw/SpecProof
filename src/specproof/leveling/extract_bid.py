"""Structured commercial and lead-time extraction from supplier bid documents."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from dateutil import parser as date_parser
from pydantic import BaseModel, Field

from specproof.compliance.verifier import verify_quote_on_page
from specproof.ingest.loaders import normalize_text
from specproof.llm.client import LLMClient, LLMError
from specproof.schemas import BidSummary, Chunk, Citation, ComplianceReport, DocumentIR, Status


class _QuotedField(BaseModel):
    value: Optional[Any] = None
    quote: Optional[str] = None
    page: Optional[int] = None


class _BidExtractionLLM(BaseModel):
    vendor_name: Optional[_QuotedField] = None
    base_price: Optional[_QuotedField] = None
    currency: Optional[_QuotedField] = None
    lead_time_weeks: Optional[_QuotedField] = None
    lead_time_basis: Optional[_QuotedField] = None
    quote_valid_until: Optional[_QuotedField] = None
    delivery_terms: Optional[_QuotedField] = None
    payment_terms: Optional[_QuotedField] = None
    escalation_clause: Optional[_QuotedField] = None
    alternates: list[dict[str, Any]] = Field(default_factory=list)


_BID_FIELDS_SCHEMA_HINT = json.dumps(
    {
        "vendor_name": {"value": "string|null", "quote": "verbatim quote|null", "page": "int|null"},
        "base_price": {"value": "number|null", "quote": "verbatim quote|null", "page": "int|null"},
        "currency": {"value": "USD|EUR|...|null", "quote": "verbatim quote|null", "page": "int|null"},
        "lead_time_weeks": {"value": "number|null", "quote": "verbatim quote|null", "page": "int|null"},
        "lead_time_basis": {
            "value": "from_order|from_approved_submittals|unspecified|null",
            "quote": "verbatim quote|null",
            "page": "int|null",
        },
        "quote_valid_until": {"value": "YYYY-MM-DD|null", "quote": "verbatim quote|null", "page": "int|null"},
        "delivery_terms": {"value": "string|null", "quote": "verbatim quote|null", "page": "int|null"},
        "payment_terms": {"value": "string|null", "quote": "verbatim quote|null", "page": "int|null"},
        "escalation_clause": {"value": "true|false|null", "quote": "verbatim quote|null", "page": "int|null"},
        "alternates": [{"label": "string", "price": "number|null", "quote": "verbatim quote", "page": "int"}],
    },
    indent=2,
)


def _verify_field_citation(
    field: Optional[_QuotedField],
    doc: DocumentIR,
) -> tuple[Optional[Any], Optional[Citation]]:
    if field is None or field.value is None:
        return None, None
    quote = (field.quote or "").strip()
    if not quote:
        return None, None
    pages = doc.pages
    if field.page and 1 <= field.page <= len(pages):
        p = pages[field.page - 1]
        ok, ratio = verify_quote_on_page(quote, p)
        if ok:
            return field.value, Citation(
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                page=p.page_number,
                quote=normalize_text(quote),
                verified=True,
                match_ratio=ratio,
            )
    # Fallback: search all pages if page number was slightly off
    for p in pages:
        ok, ratio = verify_quote_on_page(quote, p)
        if ok:
            return field.value, Citation(
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                page=p.page_number,
                quote=normalize_text(quote),
                verified=True,
                match_ratio=ratio,
            )
    return None, None


def _parse_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = str(val).replace("$", "").replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_iso_date(val: Any) -> Optional[str]:
    if not val:
        return None
    try:
        dt = date_parser.parse(str(val))
        return dt.date().isoformat()
    except Exception:
        return None


def extract_bid_summary(
    bid_id: str,
    bid_doc: DocumentIR,
    bid_chunks: list[Chunk],
    compliance_report: ComplianceReport,
    llm: LLMClient,
) -> tuple[BidSummary, list[Citation]]:
    """Extract quote-verified commercial & schedule fields from a bid document."""
    # Select high-signal chunks (first 2 pages + commercial/pricing/lead-time chunks, capped for quota)
    commercial_kw = (
        "price",
        "total",
        "$",
        "usd",
        "lead time",
        "weeks",
        "valid",
        "fob",
        "delivery",
        "payment",
        "escalat",
        "alternate",
        "option",
        "exclu",
        "proposal",
        "quotation",
    )
    selected: list[Chunk] = []
    seen_ids: set[str] = set()
    for ch in bid_chunks:
        low = ch.text.lower()
        if ch.page <= 2 or any(kw in low for kw in commercial_kw):
            if ch.chunk_id not in seen_ids:
                selected.append(ch)
                seen_ids.add(ch.chunk_id)
        if len(selected) >= 12:
            break
    if not selected:
        selected = bid_chunks[:8]

    chunks_text = "\n\n---\n\n".join(
        f"[Page {ch.page} | {ch.chunk_id}]\n{ch.raw_text}" for ch in selected
    )

    open_questions: list[str] = []
    extracted: Optional[_BidExtractionLLM] = None
    try:
        extracted = llm.chat_json(
            "bid_extraction",
            {"chunks": chunks_text, "bid_fields_schema": _BID_FIELDS_SCHEMA_HINT},
            _BidExtractionLLM,
            max_tokens=1024,
        )
    except LLMError as exc:
        open_questions.append(f"Commercial extraction failed ({exc}); review bid manually.")

    vendor_name: Optional[str] = None
    base_price: Optional[float] = None
    currency: Optional[str] = None
    price_cits: list[Citation] = []
    lead_weeks: Optional[float] = None
    lead_basis: Optional[Literal["from_order", "from_approved_submittals", "unspecified"]] = None
    lead_time_cits: list[Citation] = []
    valid_until: Optional[str] = None
    delivery_terms: Optional[str] = None
    payment_terms: Optional[str] = None
    escalation_clause: Optional[bool] = None
    alternates: list[dict[str, Any]] = []
    other_cits: list[Citation] = []

    if extracted is not None:
        v_val, v_cit = _verify_field_citation(extracted.vendor_name, bid_doc)
        if v_val and v_cit:
            vendor_name = str(v_val).strip()
            other_cits.append(v_cit)

        p_val, p_cit = _verify_field_citation(extracted.base_price, bid_doc)
        parsed_p = _parse_float(p_val)
        if parsed_p is not None and p_cit:
            base_price = parsed_p
            price_cits.append(p_cit)
        elif extracted.base_price and extracted.base_price.value is not None:
            open_questions.append("Extracted base price could not be quote-verified on cited page.")

        c_val, c_cit = _verify_field_citation(extracted.currency, bid_doc)
        if c_val and c_cit:
            currency = str(c_val).strip().upper()

        lt_val, lt_cit = _verify_field_citation(extracted.lead_time_weeks, bid_doc)
        parsed_lt = _parse_float(lt_val)
        if parsed_lt is not None and lt_cit:
            lead_weeks = parsed_lt
            lead_time_cits.append(lt_cit)
            other_cits.append(lt_cit)
        elif extracted.lead_time_weeks and extracted.lead_time_weeks.value is not None:
            open_questions.append("Extracted lead time could not be quote-verified on cited page.")

        lb_val, lb_cit = _verify_field_citation(extracted.lead_time_basis, bid_doc)
        if lb_val in ("from_order", "from_approved_submittals", "unspecified") and lb_cit:
            lead_basis = lb_val  # type: ignore[assignment]
            if not any(c.page == lb_cit.page and c.quote == lb_cit.quote for c in lead_time_cits):
                lead_time_cits.append(lb_cit)
            other_cits.append(lb_cit)
        elif lead_weeks is not None:
            lead_basis = "unspecified"

        q_val, q_cit = _verify_field_citation(extracted.quote_valid_until, bid_doc)
        if q_val and q_cit:
            valid_until = _parse_iso_date(q_val)
            other_cits.append(q_cit)

        d_val, d_cit = _verify_field_citation(extracted.delivery_terms, bid_doc)
        if d_val and d_cit:
            delivery_terms = str(d_val).strip()
            other_cits.append(d_cit)

        pay_val, pay_cit = _verify_field_citation(extracted.payment_terms, bid_doc)
        if pay_val and pay_cit:
            payment_terms = str(pay_val).strip()
            other_cits.append(pay_cit)

        esc_val, esc_cit = _verify_field_citation(extracted.escalation_clause, bid_doc)
        if isinstance(esc_val, bool) and esc_cit:
            escalation_clause = esc_val
            other_cits.append(esc_cit)

        for alt in extracted.alternates:
            q = str(alt.get("quote") or "").strip()
            pg = alt.get("page")
            if not q:
                continue
            verified_alt = False
            for p in bid_doc.pages:
                if pg and p.page_number != pg:
                    continue
                ok, _ = verify_quote_on_page(q, p)
                if ok:
                    verified_alt = True
                    break
            if verified_alt:
                alternates.append(
                    {
                        "label": str(alt.get("label") or "Alternate"),
                        "price": _parse_float(alt.get("price")),
                        "quote": normalize_text(q),
                        "page": pg,
                    }
                )

    if base_price is None:
        open_questions.append("Confirm lump-sum base bid price and currency.")
    if lead_weeks is None:
        open_questions.append("Confirm equipment manufacturing lead time in weeks and start trigger.")
    if valid_until is None:
        open_questions.append("Confirm quote validity expiration date.")

    cond_counts = compliance_report.summary.get(
        "condition_status_counts",
        {s.value: 0 for s in Status},
    )

    summary = BidSummary(
        bid_id=bid_id,
        vendor_name=vendor_name,
        base_price=base_price,
        currency=currency or ("USD" if base_price is not None else None),
        price_citations=price_cits,
        lead_time_weeks=lead_weeks,
        lead_time_basis=lead_basis,
        lead_time_citations=lead_time_cits,
        quote_valid_until=valid_until,
        delivery_terms=delivery_terms,
        payment_terms=payment_terms,
        escalation_clause=escalation_clause,
        alternates=alternates,
        compliance_summary=cond_counts,
        open_questions=open_questions,
    )
    return summary, other_cits

