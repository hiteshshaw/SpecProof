"""Unit and integration tests for bid leveling, schedule math, scope logic, and reports."""

from __future__ import annotations

import json
from pathlib import Path

from specproof.leveling.pipeline import run_leveling
from specproof.leveling.report import write_leveling_outputs
from specproof.leveling.schedule import assess_bid_schedule
from specproof.llm.client import LLMClient, MockLLMHandler
from specproof.schemas import BidSummary, ProjectContext
from specproof.telemetry import RunTracer


def test_schedule_float_math_and_approval_ambiguity() -> None:
    ctx = ProjectContext(need_by_date="2027-06-01", assumed_award_date="2027-01-01")

    bid_order = BidSummary(
        bid_id="B1",
        lead_time_weeks=18.0,
        lead_time_basis="from_order",
        compliance_summary={},
    )
    s1 = assess_bid_schedule(bid_order, ctx)
    # 18 * 7 = 126 days -> 2027-05-07 -> float 25 days -> low risk
    assert s1.estimated_delivery_date == "2027-05-07"
    assert s1.float_days == 25
    assert s1.risk == "low"

    bid_sub = BidSummary(
        bid_id="B2",
        lead_time_weeks=18.0,
        lead_time_basis="from_approved_submittals",
        compliance_summary={},
    )
    s2 = assess_bid_schedule(bid_sub, ctx)
    assert s2.estimated_delivery_date is None
    assert s2.risk == "unknown"

    ctx_with_app = ProjectContext(
        need_by_date="2027-06-01",
        assumed_award_date="2027-01-01",
        approval_duration_days=42,
    )
    s3 = assess_bid_schedule(bid_sub, ctx_with_app)
    assert s3.float_days == -17
    assert s3.risk == "high"


def test_end_to_end_leveling_pipeline_mock_llm(tmp_path: Path) -> None:
    spec = tmp_path / "spec.txt"
    spec.write_text(
        "PART 2 - PRODUCTS\n"
        "2.1 RATINGS\n"
        "A. Rated continuous current shall be 2000 A.\n"
        "B. Provide startup and commissioning support.\n",
        encoding="utf-8",
    )
    bid1 = tmp_path / "bid1.txt"
    bid1.write_text(
        "SYNTHETIC TEST FIXTURE - Northwind Switchgear Co.\n"
        "Base Price: $420,000 USD.\n"
        "Lead Time: 16 weeks from order.\n"
        "Quote valid until 2027-02-01.\n"
        "Continuous current rating: 2000 A.\n"
        "Exclusions: Startup and commissioning support is excluded.\n",
        encoding="utf-8",
    )
    bid2 = tmp_path / "bid2.txt"
    bid2.write_text(
        "SYNTHETIC TEST FIXTURE - Meridian Electrical Mfg.\n"
        "Base Price: $445,000 USD.\n"
        "Lead Time: 14 weeks from order.\n"
        "Quote valid until 2027-02-15.\n"
        "Continuous current rating: 2000 A.\n"
        "Startup and commissioning support is included in base scope.\n",
        encoding="utf-8",
    )

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if prompt_name == "requirement_decomposition":
            text = variables["text"]
            if "2000 A" in text:
                return json.dumps(
                    {
                        "conditions": [
                            {
                                "text": "Continuous current >= 2000 A",
                                "kind": "numeric",
                                "mandatory": True,
                                "attribute": "continuous_current",
                                "operator": ">=",
                                "required_value": "2000",
                                "required_unit": "A",
                                "source_span": "Rated continuous current shall be 2000 A.",
                            }
                        ]
                    }
                )
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": "Provide startup and commissioning support",
                            "kind": "deliverable",
                            "mandatory": True,
                            "attribute": None,
                            "operator": "present",
                            "required_value": None,
                            "required_unit": None,
                            "source_span": "Provide startup and commissioning support.",
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            chunks_txt = variables["chunks_with_ids_and_pages"]
            cond_txt = variables["condition_json"]
            if "2000 A" in cond_txt:
                return json.dumps(
                    {
                        "status": "complies",
                        "supporting_chunk_ids": [],
                        "quote": "Continuous current rating: 2000 A.",
                        "reasoning": "Meets 2000 A.",
                        "self_confidence": 0.95,
                    }
                )
            if "excluded" in chunks_txt.lower():
                return json.dumps(
                    {
                        "status": "deviates",
                        "supporting_chunk_ids": [],
                        "quote": "Startup and commissioning support is excluded.",
                        "reasoning": "Explicitly excluded.",
                        "self_confidence": 0.95,
                    }
                )
            return json.dumps(
                {
                    "status": "complies",
                    "supporting_chunk_ids": [],
                    "quote": "Startup and commissioning support is included in base scope.",
                    "reasoning": "Included in base scope.",
                    "self_confidence": 0.95,
                }
            )
        if prompt_name == "entailment":
            q = variables["quote"].lower()
            if "excluded" in q:
                return json.dumps({"relation": "contradicts", "rationale": "Excluded."})
            return json.dumps({"relation": "supports", "rationale": "Matches."})
        if prompt_name == "bid_extraction":
            c = variables["chunks"]
            if "Northwind" in c:
                return json.dumps(
                    {
                        "vendor_name": {"value": "Northwind Switchgear Co.", "quote": "Northwind Switchgear Co.", "page": 1},
                        "base_price": {"value": 420000, "quote": "Base Price: $420,000 USD.", "page": 1},
                        "currency": {"value": "USD", "quote": "Base Price: $420,000 USD.", "page": 1},
                        "lead_time_weeks": {"value": 16, "quote": "Lead Time: 16 weeks from order.", "page": 1},
                        "lead_time_basis": {"value": "from_order", "quote": "16 weeks from order.", "page": 1},
                        "quote_valid_until": {"value": "2027-02-01", "quote": "Quote valid until 2027-02-01.", "page": 1},
                    }
                )
            return json.dumps(
                {
                    "vendor_name": {"value": "Meridian Electrical Mfg.", "quote": "Meridian Electrical Mfg.", "page": 1},
                    "base_price": {"value": 445000, "quote": "Base Price: $445,000 USD.", "page": 1},
                    "currency": {"value": "USD", "quote": "Base Price: $445,000 USD.", "page": 1},
                    "lead_time_weeks": {"value": 14, "quote": "Lead Time: 14 weeks from order.", "page": 1},
                    "lead_time_basis": {"value": "from_order", "quote": "14 weeks from order.", "page": 1},
                    "quote_valid_until": {"value": "2027-02-15", "quote": "Quote valid until 2027-02-15.", "page": 1},
                }
            )
        if prompt_name == "scope_classification":
            item = variables["scope_item"].lower()
            c = variables["chunks"]
            if "commissioning" in item:
                if "excluded" in c.lower():
                    return json.dumps(
                        {
                            "state": "excluded",
                            "quote": "Startup and commissioning support is excluded.",
                            "note": "Explicitly excluded.",
                            "self_confidence": 0.95,
                        }
                    )
                if "included in base scope" in c.lower():
                    return json.dumps(
                        {
                            "state": "included",
                            "quote": "Startup and commissioning support is included in base scope.",
                            "note": "Included.",
                            "self_confidence": 0.95,
                        }
                    )
            return json.dumps({"state": "not_stated", "quote": None, "note": "Not stated.", "self_confidence": 0.85})
        if prompt_name == "rationale_phrasing":
            return json.dumps({"reasons": ["B2 (Meridian) is award-ready; B1 has a commissioning exclusion."]})
        return "{}"

    tracer = RunTracer(run_id="test_lvl_e2e", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    ctx = ProjectContext(need_by_date="2027-06-01", assumed_award_date="2027-01-01")
    report = run_leveling(
        spec_path=spec,
        bid_paths=[bid1, bid2],
        project_context=ctx,
        llm=llm,
        tracer=tracer,
        allow_transformer=False,
    )
    assert report.recommendation.ranked_bids[0]["bid_id"] == "B2"
    assert report.recommendation.ranked_bids[0]["award_ready"] is True
    assert report.recommendation.ranked_bids[1]["award_ready"] is False

    outputs = write_leveling_outputs(report, tmp_path / "out")
    assert outputs["json"].exists()
    assert outputs["markdown"].exists()
    assert outputs["csv"].exists()
    assert report.skipped_paragraphs_count == len(report.skipped_paragraphs)


def test_schedule_and_price_citations_and_unverified_markers(tmp_path: Path) -> None:
    from specproof.leveling.recommend import build_recommendation_and_clarifications
    from specproof.schemas import Citation, LevelingReport

    ctx = ProjectContext(need_by_date="2027-07-01", assumed_award_date="2027-01-15")
    lt_cit = Citation(
        doc_id="b1",
        doc_name="bid1.pdf",
        page=1,
        quote="Lead Time: 16 weeks from order.",
        verified=True,
        match_ratio=1.0,
    )
    pr_cit = Citation(
        doc_id="b1",
        doc_name="bid1.pdf",
        page=1,
        quote="Base Bid Lump-Sum Price: $420,000 USD.",
        verified=True,
        match_ratio=1.0,
    )
    bid_verified = BidSummary(
        bid_id="B1",
        vendor_name="Northwind",
        base_price=420000.0,
        price_citations=[pr_cit],
        lead_time_weeks=16.0,
        lead_time_basis="from_order",
        lead_time_citations=[lt_cit],
        compliance_summary={"complies": 1, "deviates": 0, "missing": 0, "needs_human_review": 0},
    )
    bid_unverified = BidSummary(
        bid_id="B2",
        vendor_name="MysteryCo",
        base_price=410000.0,
        price_citations=[],
        lead_time_weeks=12.0,
        lead_time_basis="from_order",
        lead_time_citations=[],
        compliance_summary={"complies": 1, "deviates": 0, "missing": 0, "needs_human_review": 0},
    )
    s1 = assess_bid_schedule(bid_verified, ctx)
    s2 = assess_bid_schedule(bid_unverified, ctx)
    assert len(s1.citations) == 1 and s1.citations[0].page == 1
    assert s2.citations == []
    assert any("unverified" in a.lower() for a in s2.assumptions)

    rec, clars = build_recommendation_and_clarifications(
        bids=[bid_verified, bid_unverified],
        compliance_reports={},
        scope_cells=[],
        scope_items=[],
        schedules=[s1, s2],
        risk_flags=[],
        ctx=ctx,
    )
    rb_map = {r["bid_id"]: r for r in rec.ranked_bids}
    assert rb_map["B1"]["price_verified"] is True
    assert len(rb_map["B1"]["price_citations"]) == 1
    assert len(rb_map["B1"]["schedule_citations"]) == 1
    assert rb_map["B2"]["price_verified"] is False
    assert "[unverified]" in rb_map["B2"]["price_arithmetic"]

    rep = LevelingReport(
        run_id="test_unv",
        generated_at="2026-12-06T00:00:00Z",
        project_context=ctx.model_dump(),
        bids=[bid_verified, bid_unverified],
        scope_matrix=[],
        scope_items=[],
        schedule=[s1, s2],
        risk_flags=[],
        recommendation=rec,
        clarifications=clars,
        model_info={},
        cost_latency={},
    )
    md_text = write_leveling_outputs(rep, tmp_path / "out")["markdown"].read_text(encoding="utf-8")
    assert "Lead Time: 16 weeks from order." in md_text
    assert "Base Bid Lump-Sum Price: $420,000 USD." in md_text
    assert "[unverified]" in md_text


def test_unknown_schedule_clarification_and_collapse_generic_checklist() -> None:
    from specproof.leveling.recommend import build_recommendation_and_clarifications
    from specproof.schemas import ScopeCell, ScopeState

    ctx = ProjectContext(need_by_date="2027-07-01", assumed_award_date="2027-01-15")
    b1 = BidSummary(
        bid_id="B1",
        vendor_name="Alpha",
        base_price=100000.0,
        lead_time_weeks=20.0,
        lead_time_basis="from_approved_submittals",
        compliance_summary={"complies": 2, "deviates": 0, "missing": 0, "needs_human_review": 0},
    )
    b2 = BidSummary(
        bid_id="B2",
        vendor_name="Beta",
        base_price=110000.0,
        lead_time_weeks=12.0,
        lead_time_basis="from_order",
        compliance_summary={"complies": 2, "deviates": 0, "missing": 0, "needs_human_review": 0},
    )
    s1 = assess_bid_schedule(b1, ctx)
    s2 = assess_bid_schedule(b2, ctx)
    assert s1.risk == "unknown"

    scope_items = [
        {"id": "spec_scada", "label": "SCADA Communications", "source": "spec (2.2)"},
        {"id": "training", "label": "Owner / Operator Training", "source": "generic_checklist"},
        {"id": "seismic_cert", "label": "Seismic / Special Certifications", "source": "generic_checklist"},
    ]
    scope_cells = [
        ScopeCell(scope_item_id="spec_scada", bid_id="B1", state=ScopeState.not_stated, confidence=0.9),
        ScopeCell(scope_item_id="spec_scada", bid_id="B2", state=ScopeState.not_stated, confidence=0.9),
        ScopeCell(scope_item_id="training", bid_id="B1", state=ScopeState.not_stated, confidence=0.9),
        ScopeCell(scope_item_id="training", bid_id="B2", state=ScopeState.not_stated, confidence=0.9),
        ScopeCell(scope_item_id="seismic_cert", bid_id="B1", state=ScopeState.not_stated, confidence=0.9),
        ScopeCell(scope_item_id="seismic_cert", bid_id="B2", state=ScopeState.not_stated, confidence=0.9),
    ]
    rec, clars = build_recommendation_and_clarifications(
        bids=[b1, b2],
        compliance_reports={},
        scope_cells=scope_cells,
        scope_items=scope_items,
        schedules=[s1, s2],
        risk_flags=[],
        ctx=ctx,
    )
    # B1 unknown schedule appears in conditions_to_resolve and high-priority clarification
    assert any("B1" in c and "schedule unknown" in c.lower() for c in rec.conditions_to_resolve)
    assert any(
        c.bid_id == "B1" and c.priority == "high" and c.related_flag == "schedule"
        for c in clars
    )
    # Generic checklist items collapsed into ONE PROJECT note; spec item keeps per-bid questions
    proj_notes = [c for c in clars if c.bid_id == "PROJECT"]
    assert len(proj_notes) == 1
    assert "Owner / Operator Training" in proj_notes[0].question
    assert "Seismic / Special Certifications" in proj_notes[0].question
    assert "consider adding to the spec/RFQ" in proj_notes[0].question
    assert not any("Training" in c.question and c.bid_id in ("B1", "B2") for c in clars)
    assert sum(1 for c in clars if "SCADA Communications" in c.question and c.bid_id in ("B1", "B2")) == 2


def test_scope_consistency_check_flags_inconsistent_classification() -> None:
    from specproof.leveling.scope_matrix import classify_scope_matrix
    from specproof.retrieval.hybrid import HybridRetriever
    from specproof.schemas import Chunk, DocumentIR, PageIR, ScopeState

    # 1. Different verified quotes with different states (delivery_freight B1 excluded / B3 included) must stay unchanged
    fob_q = "Delivery Terms: FOB Factory (freight and offloading by buyer)."
    ddp_q = "Delivery Terms: Delivered to Site (DDP jobsite, offloading by contractor)."
    doc_b1 = DocumentIR(
        doc_id="d1",
        doc_name="northwind.pdf",
        source_path="northwind.pdf",
        file_type="pdf",
        pages=[PageIR(page_number=1, raw_text=fob_q, normalized_text=fob_q)],
    )
    doc_b3 = DocumentIR(
        doc_id="d3",
        doc_name="meridian.pdf",
        source_path="meridian.pdf",
        file_type="pdf",
        pages=[PageIR(page_number=1, raw_text=ddp_q, normalized_text=ddp_q)],
    )
    c1 = Chunk(chunk_id="b1:1:0", doc_id="d1", doc_name="northwind.pdf", page=1, text=fob_q, raw_text=fob_q)
    c3 = Chunk(chunk_id="b3:1:0", doc_id="d3", doc_name="meridian.pdf", page=1, text=ddp_q, raw_text=ddp_q)

    def freight_responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        ch = variables["chunks"]
        if "FOB Factory" in ch:
            return json.dumps(
                {"state": "excluded", "quote": fob_q, "chunk_id": "b1:1:0", "note": "FOB buyer freight.", "self_confidence": 0.95}
            )
        return json.dumps(
            {"state": "included", "quote": ddp_q, "chunk_id": "b3:1:0", "note": "DDP site.", "self_confidence": 0.95}
        )

    cells_df, warnings_df = classify_scope_matrix(
        scope_items=[{"id": "delivery_freight", "label": "Delivery to Site / Freight", "source": "generic_checklist"}],
        bid_docs={"B1": doc_b1, "B3": doc_b3},
        retrievers={
            "B1": HybridRetriever([c1], allow_transformer=False, use_dense=False),
            "B3": HybridRetriever([c3], allow_transformer=False, use_dense=False),
        },
        llm=LLMClient(provider_names=["mock"], mock_handler=MockLLMHandler(freight_responder)),
    )
    df_map = {c.bid_id: c for c in cells_df}
    assert df_map["B1"].state == ScopeState.excluded
    assert df_map["B3"].state == ScopeState.included
    assert not any("Inconsistent" in w for w in warnings_df)

    # 2. Near-identical verified quotes (equal or one contains the other) with different states must be flagged
    q_short = "Microprocessor relays with Modbus TCP Ethernet"
    q_long = "6. Protection & Communications: Microprocessor relays with Modbus TCP Ethernet interface."
    d_q1 = DocumentIR(doc_id="q1", doc_name="q1.pdf", source_path="q1.pdf", file_type="pdf", pages=[PageIR(page_number=2, raw_text=q_short, normalized_text=q_short)])
    d_q2 = DocumentIR(doc_id="q2", doc_name="q2.pdf", source_path="q2.pdf", file_type="pdf", pages=[PageIR(page_number=2, raw_text=q_long, normalized_text=q_long)])
    ch_q1 = Chunk(chunk_id="q1:2:0", doc_id="q1", doc_name="q1.pdf", page=2, text=q_short, raw_text=q_short)
    ch_q2 = Chunk(chunk_id="q2:2:0", doc_id="q2", doc_name="q2.pdf", page=2, text=q_long, raw_text=q_long)

    def near_id_responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if "Protection & Communications" in variables["chunks"]:
            return json.dumps({"state": "included", "quote": q_long, "chunk_id": "q2:2:0", "note": "Included.", "self_confidence": 0.9})
        return json.dumps({"state": "qualified", "quote": q_short, "chunk_id": "q1:2:0", "note": "Qualified.", "self_confidence": 0.9})

    cells_id, warnings_id = classify_scope_matrix(
        scope_items=[{"id": "controls_comms", "label": "Controls, SCADA & Communications Interface", "source": "spec (2.2)"}],
        bid_docs={"B1": d_q1, "B2": d_q2},
        retrievers={
            "B1": HybridRetriever([ch_q1], allow_transformer=False, use_dense=False),
            "B2": HybridRetriever([ch_q2], allow_transformer=False, use_dense=False),
        },
        llm=LLMClient(provider_names=["mock"], mock_handler=MockLLMHandler(near_id_responder)),
    )
    assert len(cells_id) == 2
    for cell in cells_id:
        assert cell.state == ScopeState.needs_human_review
        assert "inconsistent_classification" in cell.review_reasons
    assert any("Inconsistent scope classification" in w for w in warnings_id)


def test_cli_level_accepts_pin_provider_approval_days_and_allowance(tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner
    from specproof import cli
    from specproof.schemas import LevelingReport, Recommendation

    spec = tmp_path / "s.txt"
    b1 = tmp_path / "b1.txt"
    b2 = tmp_path / "b2.txt"
    for f in (spec, b1, b2):
        f.write_text("dummy", encoding="utf-8")

    captured: dict = {}

    def fake_ensure() -> None:
        return None

    def fake_run_leveling(spec_path, bid_paths, project_context, compliance_options=None, llm=None, tracer=None, **kw):
        captured["ctx"] = project_context
        captured["provider_names"] = llm.provider_names if llm else None
        captured["allow_failover"] = llm.allow_failover if llm else None
        return LevelingReport(
            run_id="cli_lvl",
            generated_at="2026-12-06T00:00:00Z",
            project_context=project_context.model_dump(),
            bids=[],
            scope_matrix=[],
            scope_items=[],
            schedule=[],
            risk_flags=[],
            recommendation=Recommendation(
                decision="no_recommendation_human_review",
                ranked_bids=[],
                reasons=["test"],
                conditions_to_resolve=[],
                confidence=0.8,
            ),
            clarifications=[],
            model_info={},
            cost_latency={},
        )

    monkeypatch.setattr(cli, "_ensure_provider_configured", fake_ensure)
    monkeypatch.setattr(cli, "run_leveling", fake_run_leveling)

    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "level",
            str(spec),
            str(b1),
            str(b2),
            "--need-by",
            "2027-07-01",
            "--assumed-award",
            "2027-01-15",
            "--approval-days",
            "30",
            "--allowance",
            "delivery_freight=8000",
            "--allowance",
            "commissioning_startup=25000",
            "--pin-provider",
            "nvidia",
            "--out",
            str(tmp_path / "out_cli"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["provider_names"] == ["nvidia"]
    assert captured["allow_failover"] is False
    assert captured["ctx"].approval_duration_days == 30
    assert captured["ctx"].allowances == {"delivery_freight": 8000.0, "commissioning_startup": 25000.0}


def test_scope_not_stated_absence_check_and_three_bid_consistency(monkeypatch) -> None:
    from specproof.leveling.scope_matrix import classify_scope_matrix
    from specproof.retrieval.hybrid import HybridRetriever
    from specproof.schemas import Chunk, DocumentIR, PageIR, ScopeState

    # 1. Scope absence check: B1 misses page 7 hit ("DNP3" / "IEC 61850") in top-1 retrieval -> re-judged -> unclear -> possible_retrieval_miss;
    #    and B2 stays not_stated with absence_checked=True + search terms; running header "Modbus" on every page is ignored.
    b1_pages = [
        PageIR(page_number=i, raw_text=f"Modbus Switchgear Bulletin\nPage {i} enclosure dimensions.", normalized_text=f"Modbus Switchgear Bulletin\nPage {i} enclosure dimensions.")
        for i in range(1, 7)
    ] + [
        PageIR(page_number=7, raw_text="Modbus Switchgear Bulletin\nRelay supports DNP3 and IEC 61850 SCADA telemetry.", normalized_text="Modbus Switchgear Bulletin\nRelay supports DNP3 and IEC 61850 SCADA telemetry.")
    ]
    b1_chunks = [
        Chunk(chunk_id=f"b1:{p.page_number}:0", doc_id="b1", doc_name="b1.pdf", page=p.page_number, text=p.raw_text, raw_text=p.raw_text)
        for p in b1_pages
    ]
    b2_pages = [
        PageIR(page_number=i, raw_text=f"Modbus Switchgear Bulletin\nPage {i} mechanical layout.", normalized_text=f"Modbus Switchgear Bulletin\nPage {i} mechanical layout.")
        for i in range(1, 7)
    ]
    b2_chunks = [
        Chunk(chunk_id=f"b2:{p.page_number}:0", doc_id="b2", doc_name="b2.pdf", page=p.page_number, text=p.raw_text, raw_text=p.raw_text)
        for p in b2_pages
    ]
    doc1 = DocumentIR(doc_id="b1", doc_name="b1.pdf", source_path="b1.pdf", file_type="pdf", pages=b1_pages)
    doc2 = DocumentIR(doc_id="b2", doc_name="b2.pdf", source_path="b2.pdf", file_type="pdf", pages=b2_pages)

    orig_search = HybridRetriever.search

    def only_p1_search(self, *args, **kwargs):
        res = orig_search(self, *args, **kwargs)
        res.chunks = [self.chunks[0]]
        res.scores = [0.5]
        return res

    monkeypatch.setattr(HybridRetriever, "search", only_p1_search)

    def abs_responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        return json.dumps({"state": "not_stated", "quote": None, "note": "Unclear telemetry status.", "self_confidence": 0.7})

    cells_abs, _ = classify_scope_matrix(
        scope_items=[
            {
                "id": "controls_comms",
                "label": "Controls, SCADA & Communications Interface",
                "source": "spec (2.2)",
                "query": "Controls SCADA Communications",
                "evidence_hints": ["modbus", "dnp3", "iec 61850", "ethernet", "scada"],
            }
        ],
        bid_docs={"B1": doc1, "B2": doc2},
        retrievers={
            "B1": HybridRetriever(b1_chunks, allow_transformer=False, use_dense=False),
            "B2": HybridRetriever(b2_chunks, allow_transformer=False, use_dense=False),
        },
        llm=LLMClient(provider_names=["mock"], mock_handler=MockLLMHandler(abs_responder)),
    )
    c_map = {c.bid_id: c for c in cells_abs}
    assert c_map["B1"].state == ScopeState.needs_human_review
    assert "possible_retrieval_miss" in c_map["B1"].review_reasons
    assert "page(s) [7]" in (c_map["B1"].note or "")
    assert c_map["B2"].state == ScopeState.not_stated
    assert c_map["B2"].absence_checked is True
    assert "dnp3" in c_map["B2"].absence_search_terms
    assert "modbus" not in c_map["B2"].absence_search_terms  # filtered due to running header / >30% DF

    # 2. Verify ProjectContext reads max_review_share_for_award from config (default 0.25, never null)
    monkeypatch.undo()
    default_ctx = ProjectContext(need_by_date="2027-07-01")
    assert default_ctx.max_review_share_for_award == 0.25

    # 3. Concurrency=3 mock execution on classify_scope_matrix keeps deterministic bid order & flags near-identical differing verified quotes
    ev_1 = "Microprocessor relays with Modbus TCP Ethernet included."
    ev_2 = "Microprocessor relays with Modbus TCP Ethernet included."
    ev_3 = "Protection & Communications: Microprocessor relays with Modbus TCP Ethernet included."
    three_docs = {}
    three_rets = {}
    for bid_id, txt in [("B1", ev_1), ("B2", ev_2), ("B3", ev_3)]:
        three_docs[bid_id] = DocumentIR(
            doc_id=bid_id,
            doc_name=f"{bid_id}.pdf",
            source_path=f"{bid_id}.pdf",
            file_type="pdf",
            pages=[PageIR(page_number=2, raw_text=txt, normalized_text=txt)],
        )
        ch = Chunk(chunk_id=f"{bid_id}:2:0", doc_id=bid_id, doc_name=f"{bid_id}.pdf", page=2, text=txt, raw_text=txt)
        three_rets[bid_id] = HybridRetriever([ch], allow_transformer=False, use_dense=False)

    def three_bid_responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if "Protection & Communications" in variables["chunks"]:
            return json.dumps({"state": "included", "quote": ev_3, "chunk_id": "B3:2:0", "note": "Included.", "self_confidence": 0.9})
        return json.dumps({"state": "qualified", "quote": ev_1, "note": "Qualified.", "self_confidence": 0.9})

    cells_3, warnings_3 = classify_scope_matrix(
        scope_items=[
            {
                "id": "controls_comms",
                "label": "Controls, SCADA & Communications Interface",
                "source": "spec (2.2)",
                "query": "Controls SCADA Communications modbus ethernet",
                "evidence_hints": ["modbus", "modbus tcp", "ethernet", "scada", "communications"],
            }
        ],
        bid_docs=three_docs,
        retrievers=three_rets,
        llm=LLMClient(provider_names=["mock"], mock_handler=MockLLMHandler(three_bid_responder), max_concurrency=3),
        concurrency=3,
    )
    assert len(cells_3) == 3
    for c in cells_3:
        assert c.state == ScopeState.needs_human_review
        assert "inconsistent_classification" in c.review_reasons
    assert any("['B1', 'B2', 'B3']" in w for w in warnings_3)


def test_tiered_recommendation_policy_all_three_outcomes() -> None:
    from specproof.leveling.recommend import build_recommendation_and_clarifications
    from specproof.schemas import (
        Citation,
        ComplianceReport,
        ConditionResult,
        RequirementResult,
        ReviewReason,
        Status,
    )

    def _cit(doc: str, q: str) -> Citation:
        return Citation(doc_id=doc, doc_name=f"{doc}.pdf", page=1, quote=q, verified=True, match_ratio=1.0)

    def _comp(bid_id: str, total: int, review_n: int, deviates_n: int = 0) -> ComplianceReport:
        conds: list[ConditionResult] = []
        for idx in range(total):
            if idx < deviates_n:
                st, rs = Status.deviates, []
            elif idx < deviates_n + review_n:
                st, rs = Status.needs_human_review, [ReviewReason.evidence_not_subject_specific]
            else:
                st, rs = Status.complies, []
            conds.append(
                ConditionResult(
                    condition_id=f"C-{idx+1}",
                    requirement_id="R-1",
                    text=f"Condition {idx+1}",
                    kind="text",
                    mandatory=True,
                    status=st,
                    spec_citation=_cit("spec", "shall"),
                    supplier_citations=[_cit(bid_id, "evidence")] if st != Status.missing else [],
                    reasoning="test",
                    confidence=0.9 if st == Status.complies else 0.5,
                    review_reasons=rs,
                )
            )
        req = RequirementResult(
            requirement_id="R-1",
            spec_section="2.1",
            text="Req",
            mandatory=True,
            status=Status.deviates if deviates_n else (Status.needs_human_review if review_n else Status.complies),
            conditions=conds,
            confidence=0.8,
            review_reasons=[],
        )
        return ComplianceReport(
            run_id="t",
            generated_at="2026-12-06T00:00:00Z",
            spec_doc_id="spec",
            supplier_doc_id=bid_id,
            requirements=[req],
            summary={
                "total_conditions": total,
                "condition_status_counts": {
                    "complies": total - review_n - deviates_n,
                    "deviates": deviates_n,
                    "missing": 0,
                    "needs_human_review": review_n,
                },
            },
            model_info={},
            cost_latency={},
        )

    bid_a = BidSummary(
        bid_id="B1",
        vendor_name="CleanCo",
        base_price=400000.0,
        price_citations=[_cit("B1", "$400,000")],
        lead_time_weeks=12.0,
        lead_time_basis="from_order",
        lead_time_citations=[_cit("B1", "12 weeks from order")],
        quote_valid_until="2027-06-01",
        compliance_summary={"complies": 9, "deviates": 0, "missing": 0, "needs_human_review": 1},
    )
    bid_b = BidSummary(
        bid_id="B2",
        vendor_name="HighBidCo",
        base_price=450000.0,
        price_citations=[_cit("B2", "$450,000")],
        lead_time_weeks=12.0,
        lead_time_basis="from_order",
        lead_time_citations=[_cit("B2", "12 weeks from order")],
        quote_valid_until="2027-06-01",
        compliance_summary={"complies": 8, "deviates": 2, "missing": 0, "needs_human_review": 0},
    )

    # Tier 1: recommend_award (10% <= 25%, 0 blocking unknowns, 0 open gaps)
    ctx_ok = ProjectContext(need_by_date="2027-07-01", assumed_award_date="2027-01-15", max_review_share_for_award=0.25)
    rec_1, _ = build_recommendation_and_clarifications(
        bids=[bid_a, bid_b],
        compliance_reports={"B1": _comp("B1", 10, 1), "B2": _comp("B2", 10, 0, deviates_n=2)},
        scope_cells=[],
        scope_items=[],
        schedules=[assess_bid_schedule(bid_a, ctx_ok), assess_bid_schedule(bid_b, ctx_ok)],
        risk_flags=[],
        ctx=ctx_ok,
    )
    assert rec_1.decision == "recommend_award"
    assert "recommend_award" in rec_1.policy_rule_fired

    # Tier 2: recommend_with_conditions (40% > 25% non-blocking needs_human_review; all listed in conditions_to_resolve)
    bid_a_cond = bid_a.model_copy(update={"compliance_summary": {"complies": 6, "deviates": 0, "missing": 0, "needs_human_review": 4}})
    rec_2, _ = build_recommendation_and_clarifications(
        bids=[bid_a_cond, bid_b],
        compliance_reports={"B1": _comp("B1", 10, 4), "B2": _comp("B2", 10, 0, deviates_n=2)},
        scope_cells=[],
        scope_items=[],
        schedules=[assess_bid_schedule(bid_a_cond, ctx_ok), assess_bid_schedule(bid_b, ctx_ok)],
        risk_flags=[],
        ctx=ctx_ok,
    )
    assert rec_2.decision == "recommend_with_conditions"
    assert "recommend_with_conditions" in rec_2.policy_rule_fired
    assert any("Conditional award: resolve the conditions below before issuing the PO." in r for r in rec_2.reasons)
    assert sum(1 for c in rec_2.conditions_to_resolve if "compliance review" in c) == 4
    assert rec_2.conditions_to_resolve[0].startswith("B1 mandatory compliance review")

    # Raising configurable X to 50% turns that same bid into recommend_award
    ctx_50 = ProjectContext(need_by_date="2027-07-01", assumed_award_date="2027-01-15", max_review_share_for_award=0.50)
    rec_2_cfg, _ = build_recommendation_and_clarifications(
        bids=[bid_a_cond, bid_b],
        compliance_reports={"B1": _comp("B1", 10, 4), "B2": _comp("B2", 10, 0, deviates_n=2)},
        scope_cells=[],
        scope_items=[],
        schedules=[assess_bid_schedule(bid_a_cond, ctx_50), assess_bid_schedule(bid_b, ctx_50)],
        risk_flags=[],
        ctx=ctx_50,
    )
    assert rec_2_cfg.decision == "recommend_award"

    # Tier 3: no_recommendation_human_review when blocking item is unknown (schedule unknown or quote_valid_until missing)
    bid_unk = bid_a.model_copy(update={"lead_time_basis": "from_approved_submittals"})
    rec_3, _ = build_recommendation_and_clarifications(
        bids=[bid_unk, bid_b],
        compliance_reports={"B1": _comp("B1", 10, 0), "B2": _comp("B2", 10, 0, deviates_n=2)},
        scope_cells=[],
        scope_items=[],
        schedules=[assess_bid_schedule(bid_unk, ctx_ok), assess_bid_schedule(bid_b, ctx_ok)],
        risk_flags=[],
        ctx=ctx_ok,
    )
    assert rec_3.decision == "no_recommendation_human_review"
    assert "no_recommendation_human_review" in rec_3.policy_rule_fired


def test_llm_client_concurrency_and_429_backoff(tmp_path: Path, monkeypatch) -> None:
    import httpx
    from specproof.llm.providers import ProviderConfig
    from specproof.schemas import RationaleLLMOutput

    tracer = RunTracer(run_id="test_429", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], max_concurrency=3, cache_enabled=False)
    assert llm.max_concurrency == 3

    # Swap provider to a fake HTTP provider returning 429 once then 200 OK
    llm.providers = [
        ProviderConfig(name="nvidia", base_url="https://example.invalid/v1", api_key_env="NVIDIA_API_KEY", model="fake-m", max_rpm=60, requires_key=False)
    ]
    llm.allow_failover = False
    attempts = {"n": 0}
    sleeps: list[float] = []

    def fake_http(provider, messages, max_tokens, temperature):
        attempts["n"] += 1
        if attempts["n"] == 1:
            req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
            resp = httpx.Response(429, headers={"Retry-After": "1"}, text="rate limited", request=req)
            raise httpx.HTTPStatusError("429", request=req, response=resp)
        return json.dumps({"reasons": ["Recovered after 429 backoff."]}), 10, 5

    monkeypatch.setattr(llm, "_call_provider_http", fake_http)
    monkeypatch.setattr("specproof.llm.client.time.sleep", lambda s: sleeps.append(s))

    out = llm.chat_json("rationale_phrasing", {"facts_json": "{}"}, RationaleLLMOutput)
    assert out.reasons == ["Recovered after 429 backoff."]
    assert attempts["n"] == 2
    assert sleeps and sleeps[0] == 1.0
    assert tracer.http_429_count == 1
    assert tracer.cost_latency_summary()["http_429_count"] == 1


def test_scope_retrieved_chunk_hint_terms_present_and_silent_bid() -> None:
    from specproof.leveling.scope_matrix import classify_scope_matrix
    from specproof.retrieval.hybrid import HybridRetriever
    from specproof.schemas import Chunk, DocumentIR, PageIR, ScopeState

    nw_text = (
        "6. Protection & Metering: Microprocessor relays with Modbus TCP Ethernet; "
        "CT/PT digital power metering included."
    )
    silent_text = "Enclosure: NEMA 1 indoor metal-clad switchgear construction, ANSI 61 gray."
    doc_hit = DocumentIR(
        doc_id="nw",
        doc_name="northwind.pdf",
        source_path="northwind.pdf",
        file_type="pdf",
        pages=[PageIR(page_number=2, raw_text=nw_text, normalized_text=nw_text)],
    )
    doc_silent = DocumentIR(
        doc_id="si",
        doc_name="silent.pdf",
        source_path="silent.pdf",
        file_type="pdf",
        pages=[PageIR(page_number=2, raw_text=silent_text, normalized_text=silent_text)],
    )
    c_hit = Chunk(chunk_id="nw:2:0", doc_id="nw", doc_name="northwind.pdf", page=2, text=nw_text, raw_text=nw_text)
    c_sil = Chunk(chunk_id="si:2:0", doc_id="si", doc_name="silent.pdf", page=2, text=silent_text, raw_text=silent_text)

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        return json.dumps(
            {
                "state": "not_stated",
                "quote": None,
                "note": "No SCADA heading found.",
                "self_confidence": 0.9,
            }
        )

    cells, _ = classify_scope_matrix(
        scope_items=[
            {
                "id": "controls_comms",
                "label": "Controls, SCADA & Communications Interface",
                "source": "spec (2.2)",
                "query": "Controls SCADA Communications modbus ethernet",
                "evidence_hints": ["modbus", "modbus tcp", "dnp3", "iec 61850", "ethernet", "scada"],
            }
        ],
        bid_docs={"B1": doc_hit, "B2": doc_silent},
        retrievers={
            "B1": HybridRetriever([c_hit], allow_transformer=False, use_dense=False),
            "B2": HybridRetriever([c_sil], allow_transformer=False, use_dense=False),
        },
        llm=LLMClient(provider_names=["mock"], mock_handler=MockLLMHandler(responder)),
    )
    cmap = {c.bid_id: c for c in cells}

    # (a) Retrieved chunk has "Modbus TCP Ethernet" yet judge said not_stated -> needs_human_review (hint_terms_present)
    assert cmap["B1"].state == ScopeState.needs_human_review
    assert "hint_terms_present" in cmap["B1"].review_reasons
    assert "page(s) [2]" in (cmap["B1"].note or "")
    assert "Modbus TCP Ethernet" in (cmap["B1"].note or "")

    # (b) Truly silent bid stays not_stated with absence_checked=True and searched terms
    assert cmap["B2"].state == ScopeState.not_stated
    assert cmap["B2"].absence_checked is True
    assert "modbus" in cmap["B2"].absence_search_terms
    assert "scada" in cmap["B2"].absence_search_terms





