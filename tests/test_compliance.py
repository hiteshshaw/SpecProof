"""Unit and mock-LLM integration tests for compliance verification, roll-up, and calibration."""

from __future__ import annotations

import json
from pathlib import Path

from specproof.compliance.calibrate import apply_abstention, compute_calibrated_confidence
from specproof.compliance.pipeline import run_compliance
from specproof.compliance.verifier import (
    rollup_requirement,
    verify_and_build_condition_result,
    verify_quote_on_page,
)
from specproof.llm.client import LLMClient, MockLLMHandler
from specproof.schemas import (
    AtomicCondition,
    Chunk,
    Citation,
    ConditionResult,
    DocumentIR,
    JudgeLLMOutput,
    PageIR,
    ReviewReason,
    SpecRequirement,
    Status,
)
from specproof.telemetry import RunTracer


def _make_citation(quote: str = "x", page: int = 1) -> Citation:
    return Citation(
        doc_id="d1",
        doc_name="spec.txt",
        page=page,
        quote=quote,
        verified=True,
        match_ratio=1.0,
    )


def test_quote_verifier_exact_hyphenated_and_fabricated() -> None:
    page = PageIR(
        page_number=2,
        raw_text="Rated continuous current is 2000 A at 15 kV maximum voltage.",
        normalized_text="Rated continuous current is 2000 A at 15 kV maximum voltage.",
    )
    ok_exact, r_exact = verify_quote_on_page("continuous current is 2000 A", page)
    assert ok_exact is True and r_exact == 1.0

    ok_ws, _ = verify_quote_on_page("continuous   current\nis 2000 A", page)
    assert ok_ws is True

    ok_fab, r_fab = verify_quote_on_page("Rated continuous current is 4000 A", page)
    assert ok_fab is False
    assert r_fab < 0.92


def test_fabricated_quote_downgrades_to_human_review() -> None:
    page = PageIR(
        page_number=1,
        raw_text="Main bus is 1600 A copper.",
        normalized_text="Main bus is 1600 A copper.",
    )
    sup_doc = DocumentIR(
        doc_id="sup1",
        doc_name="bid.txt",
        source_path="bid.txt",
        file_type="txt",
        pages=[page],
    )
    chunk = Chunk(
        chunk_id="sup1:1:0",
        doc_id="sup1",
        doc_name="bid.txt",
        page=1,
        text="Main bus is 1600 A copper.",
        raw_text="Main bus is 1600 A copper.",
    )
    cond = AtomicCondition(
        condition_id="C1",
        requirement_id="R1",
        spec_section="2.1",
        text="Main bus shall be copper.",
        kind="boolean",
        mandatory=True,
        spec_citation=_make_citation(),
    )
    judge_out = JudgeLLMOutput(
        status=Status.complies,
        supporting_chunk_ids=["sup1:1:0"],
        quote="Main bus is 2000 A silver-plated copper.",  # Fabricated!
        reasoning="Matches spec.",
        self_confidence=0.95,
    )
    res, signals = verify_and_build_condition_result(
        cond, judge_out, [chunk], sup_doc, enable_entailment=False
    )
    assert res.status == Status.needs_human_review
    assert ReviewReason.citation_unverified in res.review_reasons
    assert signals["citation_verified"] == 0


def test_rollup_should_vs_shall() -> None:
    req = SpecRequirement(
        requirement_id="R1",
        spec_section="2.1",
        page=1,
        text="Bus shall be 2000 A and enclosure should be gray.",
        mandatory=True,
    )
    c_shall = ConditionResult(
        condition_id="C1",
        requirement_id="R1",
        text="Bus shall be 2000 A",
        kind="numeric",
        mandatory=True,
        status=Status.complies,
        spec_citation=_make_citation(),
        reasoning="OK",
        confidence=0.9,
    )
    c_should = ConditionResult(
        condition_id="C2",
        requirement_id="R1",
        text="Enclosure should be gray",
        kind="text",
        mandatory=False,
        status=Status.missing,
        spec_citation=_make_citation(),
        reasoning="Advisory not stated",
        confidence=0.8,
    )
    rolled = rollup_requirement(req, [c_shall, c_should])
    assert rolled.status == Status.complies


def test_calibration_and_abstention() -> None:
    signals_bad = {
        "citation_verified": 0,
        "match_ratio": 0.5,
        "numeric_agreement": 0,
        "retrieval_score": 0.3,
        "judge_self_confidence": 0.9,  # Overconfident LLM!
        "verifier_agreement": 0,
        "low_text_quality": 1,
    }
    conf = compute_calibrated_confidence(signals_bad, Status.complies)
    assert conf < 0.65
    cond = ConditionResult(
        condition_id="C1",
        requirement_id="R1",
        text="x",
        kind="text",
        mandatory=True,
        status=Status.complies,
        spec_citation=_make_citation(),
        reasoning="x",
        confidence=conf,
    )
    abstained = apply_abstention(cond, threshold=0.65)
    assert abstained.status == Status.needs_human_review
    assert ReviewReason.low_confidence in abstained.review_reasons


def test_end_to_end_compliance_pipeline_with_mock_llm(tmp_path: Path) -> None:
    spec_file = tmp_path / "spec.txt"
    spec_file.write_text(
        "PART 2 - PRODUCTS\n"
        "2.1 RATINGS\n"
        "A. Main bus continuous current shall be at least 2000 A.\n"
        "B. Short-circuit interrupting rating shall be 65 kA.\n"
        "C. Seismic qualification documentation shall be submitted.\n",
        encoding="utf-8",
    )
    sup_file = tmp_path / "supplier.txt"
    sup_file.write_text(
        "SYNTHETIC TEST FIXTURE - Northwind Switchgear Co.\n"
        "Rated continuous current is 2000 A.\n"
        "Circuit breaker short-circuit interrupting rating is 50 kA.\n",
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
                                "source_span": "Main bus continuous current shall be at least 2000 A.",
                            }
                        ]
                    }
                )
            if "65 kA" in text:
                return json.dumps(
                    {
                        "conditions": [
                            {
                                "text": "Short-circuit interrupting rating >= 65 kA",
                                "kind": "numeric",
                                "mandatory": True,
                                "attribute": "short_circuit_rating",
                                "operator": ">=",
                                "required_value": "65",
                                "required_unit": "kA",
                                "source_span": "Short-circuit interrupting rating shall be 65 kA.",
                            }
                        ]
                    }
                )
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": "Seismic qualification documentation submitted",
                            "kind": "deliverable",
                            "mandatory": True,
                            "attribute": None,
                            "operator": "present",
                            "required_value": None,
                            "required_unit": None,
                            "source_span": "Seismic qualification documentation shall be submitted.",
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            cond_json = variables["condition_json"]
            if "2000" in cond_json:
                return json.dumps(
                    {
                        "status": "complies",
                        "supporting_chunk_ids": [],
                        "quote": "Rated continuous current is 2000 A.",
                        "reasoning": "Matches 2000 A requirement.",
                        "self_confidence": 0.95,
                    }
                )
            if "65" in cond_json:
                return json.dumps(
                    {
                        "status": "deviates",
                        "supporting_chunk_ids": [],
                        "quote": "Circuit breaker short-circuit interrupting rating is 50 kA.",
                        "reasoning": "50 kA is below 65 kA requirement.",
                        "self_confidence": 0.95,
                    }
                )
            return json.dumps(
                {
                    "status": "missing",
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "No seismic documentation mentioned.",
                    "self_confidence": 0.85,
                }
            )
        if prompt_name == "entailment":
            q = variables["quote"]
            if "2000 A" in q:
                return json.dumps({"relation": "supports", "rationale": "Exact match."})
            return json.dumps({"relation": "contradicts", "rationale": "50 kA < 65 kA."})
        return "{}"

    tracer = RunTracer(run_id="test_comp_e2e", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    report = run_compliance(
        spec_file,
        sup_file,
        llm=llm,
        tracer=tracer,
        allow_transformer=False,
    )
    assert report.summary["total_requirements"] == 3
    counts = report.summary["requirement_status_counts"]
    assert counts["complies"] == 1
    assert counts["deviates"] == 1
    assert counts["missing"] == 1
    assert report.summary["verified_citation_rate"] == 1.0


def test_atomic_decomposition_splits_deliverables_and_qualifiers(tmp_path: Path) -> None:
    from specproof.compliance.requirements import extract_requirements
    from specproof.ingest.loaders import load_document

    spec_file = tmp_path / "multi_cond_spec.txt"
    spec_file.write_text(
        "PART 1 - GENERAL\n"
        "1.2 SUBMITTALS\n"
        "A. Contractor shall submit certified shop drawings, wiring diagrams, and time-current coordination curves prior to fabrication.\n"
        "B. Manufacturer shall provide Factory Acceptance Test (FAT) reports witnessing dielectric and mechanical operation tests.\n"
        "PART 2 - PRODUCTS\n"
        "2.2 METERING\n"
        "A. Provide revenue-grade CT/PT digital power metering on the main incoming section.\n",
        encoding="utf-8",
    )

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        t = variables["text"]
        if "shop drawings" in t:
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": "Submit certified shop drawings prior to fabrication",
                            "kind": "deliverable",
                            "mandatory": True,
                            "source_span": "certified shop drawings",
                        },
                        {
                            "text": "Submit wiring diagrams prior to fabrication",
                            "kind": "deliverable",
                            "mandatory": True,
                            "source_span": "wiring diagrams",
                        },
                        {
                            "text": "Submit time-current coordination curves prior to fabrication",
                            "kind": "deliverable",
                            "mandatory": True,
                            "source_span": "time-current coordination curves prior to fabrication",
                        },
                    ]
                }
            )
        if "FAT" in t:
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": "Provide Factory Acceptance Test (FAT) reports",
                            "kind": "deliverable",
                            "mandatory": True,
                            "source_span": "Factory Acceptance Test (FAT) reports",
                        },
                        {
                            "text": "FAT reports witness dielectric tests",
                            "kind": "boolean",
                            "mandatory": True,
                            "source_span": "witnessing dielectric",
                        },
                        {
                            "text": "FAT reports witness mechanical operation tests",
                            "kind": "boolean",
                            "mandatory": True,
                            "source_span": "mechanical operation tests",
                        },
                    ]
                }
            )
        if "revenue-grade" in t:
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": "Provide CT/PT digital power metering",
                            "kind": "deliverable",
                            "mandatory": True,
                            "source_span": "CT/PT digital power metering",
                        },
                        {
                            "text": "CT/PT power metering is revenue-grade",
                            "kind": "boolean",
                            "mandatory": True,
                            "source_span": "revenue-grade",
                        },
                        {
                            "text": "CT/PT power metering located on the main incoming section",
                            "kind": "text",
                            "mandatory": True,
                            "source_span": "on the main incoming section",
                        },
                    ]
                }
            )
        return json.dumps({"conditions": []})

    doc = load_document(spec_file)
    tracer = RunTracer(run_id="test_atomic_split", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    reqs, _, _ = extract_requirements(doc, llm, tracer=tracer, reuse_spec_cache=False)

    assert len(reqs) == 3
    total_conds = sum(len(r.conditions) for r in reqs)
    assert total_conds == 9
    assert all(c.spec_citation.verified for r in reqs for c in r.conditions)
    texts = [c.text.lower() for r in reqs for c in r.conditions]
    assert any("time-current coordination curves" in x for x in texts)
    assert any("dielectric" in x for x in texts)
    assert any("mechanical operation" in x for x in texts)
    assert any("revenue-grade" in x for x in texts)
    assert any("main incoming section" in x for x in texts)


def test_quote_by_reference_and_skipped_paragraphs(tmp_path: Path) -> None:
    spec_file = tmp_path / "spec_ref.txt"
    spec_file.write_text(
        "PART 1 - GENERAL\n"
        "1.1 OVERVIEW\n"
        "A. This document describes general site background.\n"
        "PART 2 - PRODUCTS\n"
        "2.1 RATINGS\n"
        "A. Main bus continuous current shall be 2000 A.\n",
        encoding="utf-8",
    )
    sup_file = tmp_path / "sup_ref.txt"
    sup_file.write_text(
        "Switchgear overview for data center project.\n"
        "Main bus continuous current rating is 2000 A copper.\n",
        encoding="utf-8",
    )

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if prompt_name == "requirement_decomposition":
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
                            "source_span": "Main bus continuous current shall be 2000 A.",
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            # Pick the E-line containing 2000 A by reference ID only (quote left blank!)
            e_id = "E1"
            for ln in variables["chunks_with_ids_and_pages"].splitlines():
                if "2000 A copper" in ln and ln.startswith("[E"):
                    e_id = ln.split("]")[0].lstrip("[")
                    break
            return json.dumps(
                {
                    "status": "complies",
                    "evidence_ids": [e_id],
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "Assembled from numbered evidence reference.",
                    "self_confidence": 0.95,
                }
            )
        if prompt_name == "entailment":
            return json.dumps({"relation": "supports", "rationale": "Exact match."})
        return "{}"

    tracer = RunTracer(run_id="test_qbr", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    report = run_compliance(spec_file, sup_file, llm=llm, tracer=tracer, allow_transformer=False)

    assert report.summary["skipped_paragraphs_count"] >= 1
    assert any(sp.reason == "informational" for sp in report.skipped_paragraphs)
    cond = report.requirements[0].conditions[0]
    assert cond.status == Status.complies
    assert cond.supplier_citations[0].verified is True
    assert "2000 A copper" in cond.supplier_citations[0].quote


def test_brand_named_basis_of_design_policies(tmp_path: Path) -> None:
    def _run_case(spec_line: str, tmp_sub: Path) -> ConditionResult:
        spec_file = tmp_sub / "spec.txt"
        spec_file.write_text(
            f"PART 2 - PRODUCTS\n2.1 ENCLOSURE\nA. {spec_line}\n",
            encoding="utf-8",
        )
        sup_file = tmp_sub / "sup.txt"
        sup_file.write_text(
            "Eaton VacClad-W indoor metal-clad switchgear enclosure.\n",
            encoding="utf-8",
        )

        def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
            if prompt_name == "requirement_decomposition":
                return json.dumps(
                    {
                        "conditions": [
                            {
                                "text": spec_line,
                                "kind": "standard",
                                "mandatory": True,
                                "source_span": spec_line[:120],
                            }
                        ]
                    }
                )
            if prompt_name == "judge":
                return json.dumps(
                    {
                        "status": "deviates",
                        "evidence_ids": ["E1"],
                        "supporting_chunk_ids": [],
                        "quote": "",
                        "reasoning": "Supplier offers Eaton VacClad-W instead of S&C Vista.",
                        "self_confidence": 0.92,
                    }
                )
            if prompt_name == "entailment":
                return json.dumps({"relation": "contradicts", "rationale": "Different manufacturer."})
            return "{}"

        tracer = RunTracer(run_id=f"brand_{tmp_sub.name}", trace_dir=tmp_sub)
        llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
        rep = run_compliance(spec_file, sup_file, llm=llm, tracer=tracer, allow_transformer=False)
        return rep.requirements[0].conditions[0]

    # 1. Silent on substitutions -> needs_human_review (brand_substitution)
    d1 = tmp_path / "silent"
    d1.mkdir()
    c1 = _run_case("Enclosure shall be S&C Vista pad mount enclosure.", d1)
    assert c1.status == Status.needs_human_review
    assert ReviewReason.brand_substitution in c1.review_reasons

    # 2. "or approved equal" -> needs_human_review (brand_substitution)
    d2 = tmp_path / "or_equal"
    d2.mkdir()
    c2 = _run_case("Enclosure shall be S&C Vista pad mount enclosure, or approved equal.", d2)
    assert c2.status == Status.needs_human_review
    assert ReviewReason.brand_substitution in c2.review_reasons

    # 3. Explicit "No substitutions permitted" -> deviates allowed
    d3 = tmp_path / "no_sub"
    d3.mkdir()
    c3 = _run_case("Enclosure shall be S&C Vista pad mount enclosure. No substitutions permitted.", d3)
    assert c3.status == Status.deviates


def test_subject_match_guard_and_evidence_strength(tmp_path: Path) -> None:
    page = PageIR(
        page_number=2,
        raw_text=(
            "All buses are fabricated from 100% conductivity copper.\n"
            "VacClad-W meets or exceeds ANSI/IEEE C37.20.2 for metal-clad switchgear."
        ),
        normalized_text=(
            "All buses are fabricated from 100% conductivity copper. "
            "VacClad-W meets or exceeds ANSI/IEEE C37.20.2 for metal-clad switchgear."
        ),
    )
    sup_doc = DocumentIR(
        doc_id="sup_sub",
        doc_name="sup.pdf",
        source_path="sup.pdf",
        file_type="pdf",
        pages=[page],
    )
    chunk = Chunk(
        chunk_id="sup_sub:2:0",
        doc_id="sup_sub",
        doc_name="sup.pdf",
        page=2,
        text=page.normalized_text,
        raw_text=page.raw_text,
    )

    # 1. Ground bus condition citing "All buses..." -> downgraded to evidence_not_subject_specific
    cond_ground = AtomicCondition(
        condition_id="C_GB",
        requirement_id="R_GB",
        spec_section="2.1",
        text="The ground bus shall be of high conductivity copper.",
        kind="standard",
        mandatory=True,
        spec_citation=_make_citation("ground bus"),
    )
    j_gb = JudgeLLMOutput(
        status=Status.complies,
        supporting_chunk_ids=["sup_sub:2:0"],
        quote="All buses are fabricated from 100% conductivity copper.",
        reasoning="All buses are copper.",
        self_confidence=0.9,
    )
    res_gb, _ = verify_and_build_condition_result(
        cond_ground, j_gb, [chunk], sup_doc, enable_entailment=False
    )
    assert res_gb.status == Status.needs_human_review
    assert ReviewReason.evidence_not_subject_specific in res_gb.review_reasons
    assert res_gb.evidence_strength == "inferential"

    # 2. Main bus condition citing "All buses..." -> synonym match -> complies + direct
    cond_main = AtomicCondition(
        condition_id="C_MB",
        requirement_id="R_MB",
        spec_section="2.1",
        text="Main Bus shall be copper.",
        kind="text",
        mandatory=True,
        spec_citation=_make_citation("Main Bus"),
    )
    res_mb, _ = verify_and_build_condition_result(
        cond_main, j_gb, [chunk], sup_doc, enable_entailment=False
    )
    assert res_mb.status == Status.complies
    assert res_mb.evidence_strength == "direct"

    # 3. kind=standard supplier_claim naming IEEE C37.20.2 -> complies when IEEE C37.20.2 required
    cond_std_ok = AtomicCondition(
        condition_id="C_STD1",
        requirement_id="R_STD1",
        spec_section="2.1",
        text="Switchgear shall conform to IEEE C37.20.2.",
        kind="standard",
        mandatory=True,
        spec_citation=_make_citation("IEEE C37.20.2"),
    )
    j_std = JudgeLLMOutput(
        status=Status.complies,
        supporting_chunk_ids=["sup_sub:2:0"],
        quote="VacClad-W meets or exceeds ANSI/IEEE C37.20.2 for metal-clad switchgear.",
        reasoning="Meets IEEE C37.20.2.",
        self_confidence=0.92,
    )
    res_std_ok, _ = verify_and_build_condition_result(
        cond_std_ok, j_std, [chunk], sup_doc, enable_entailment=False
    )
    assert res_std_ok.status == Status.complies
    assert res_std_ok.evidence_strength == "supplier_claim"

    # 4. kind=standard supplier_claim missing NEMA when NEMA, ANSI, IEEE required -> needs_human_review
    cond_std_miss = AtomicCondition(
        condition_id="C_STD2",
        requirement_id="R_STD2",
        spec_section="2.1",
        text="Switchgear shall comply with NEMA, ANSI, and IEEE standards.",
        kind="standard",
        mandatory=True,
        spec_citation=_make_citation("NEMA, ANSI, and IEEE"),
    )
    res_std_miss, _ = verify_and_build_condition_result(
        cond_std_miss, j_std, [chunk], sup_doc, enable_entailment=False
    )
    assert res_std_miss.status == Status.needs_human_review
    assert res_std_miss.evidence_strength == "supplier_claim"


def test_absence_check_for_missing_conditions(tmp_path: Path, monkeypatch) -> None:
    from specproof.retrieval.hybrid import HybridRetriever

    # Build supplier doc where page 7 holds buried "IEC 298" evidence outside initial top-5,
    # page 8 holds only coincidental single common words ("new" and "base"), and pentalatch is truly absent.
    spec_file = tmp_path / "spec_abs.txt"
    spec_file.write_text(
        "PART 2 - PRODUCTS\n"
        "2.1 TESTS\n"
        "A. Switchgear shall be certified arc resistant per IEC 298.\n"
        "B. Enclosure must have pentalatch mechanisms.\n"
        "C. All switchgear parts shall be new.\n",
        encoding="utf-8",
    )
    pages_txt = [
        "Switchgear enclosure general overview page 1.",
        "Switchgear enclosure certified construction page 2.",
        "Switchgear enclosure certified design page 3.",
        "Switchgear enclosure certified assembly page 4.",
        "Switchgear enclosure certified lineup page 5.",
        "Switchgear enclosure certified specification page 6.",
        "Arc-resistant enclosure option is not certified per IEC 298 internal arcing tests.",
        "This new layout uses a standard mounting base.",
    ]
    sup_file = tmp_path / "sup_abs.txt"
    sup_file.write_text("\f".join(pages_txt), encoding="utf-8")

    # Force initial top-5 retrieval to return only pages 1-5 (simulating a top-5 retrieval miss of page 7)
    orig_search = HybridRetriever.search

    def miss_p7_search(self, *args, **kwargs):
        res = orig_search(self, *args, **kwargs)
        kept = [(ch, sc) for ch, sc in zip(res.chunks, res.scores) if ch.page <= 5]
        if not kept:
            kept = [(ch, 0.5) for ch in self.chunks[:5]]
        res.chunks = [c for c, _ in kept]
        res.scores = [s for _, s in kept]
        return res

    monkeypatch.setattr(HybridRetriever, "search", miss_p7_search)

    judge_calls: list[str] = []

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if prompt_name == "requirement_decomposition":
            t = variables["text"]
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": t,
                            "kind": "standard",
                            "mandatory": True,
                            "source_span": t[:120],
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            cond_txt = variables["condition_json"]
            chunks_txt = variables["chunks_with_ids_and_pages"]
            judge_calls.append(cond_txt)
            if "IEC 298" in cond_txt and "not certified per IEC 298" in chunks_txt:
                e_id = "E1"
                for ln in chunks_txt.splitlines():
                    if "not certified per IEC 298" in ln and ln.startswith("[E"):
                        e_id = ln.split("]")[0].lstrip("[")
                        break
                return json.dumps(
                    {
                        "status": "deviates",
                        "evidence_ids": [e_id],
                        "supporting_chunk_ids": [],
                        "quote": "",
                        "reasoning": "Buried page 7 line explicitly states not certified per IEC 298.",
                        "self_confidence": 0.95,
                    }
                )
            return json.dumps(
                {
                    "status": "missing",
                    "evidence_ids": [],
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "Not found in chunks.",
                    "self_confidence": 0.85,
                }
            )
        if prompt_name == "entailment":
            return json.dumps({"relation": "contradicts", "rationale": "Explicitly not certified."})
        return "{}"

    tracer = RunTracer(run_id="test_absence", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    rep = run_compliance(spec_file, sup_file, llm=llm, tracer=tracer, allow_transformer=False)

    conds = {r.conditions[0].text: r.conditions[0] for r in rep.requirements}

    # (a) Evidence outside top-5 (page 7) was rescued by absence check -> deviates (NOT missing)
    c_iec = next(v for k, v in conds.items() if "IEC 298" in k)
    assert c_iec.status == Status.deviates
    assert c_iec.absence_checked is True
    assert c_iec.supplier_citations[0].page == 7

    # (b) Truly absent condition stays missing with absence_checked=True and searched terms
    c_penta = next(v for k, v in conds.items() if "pentalatch" in k)
    assert c_penta.status == Status.missing
    assert c_penta.absence_checked is True
    assert any("pentalatch" in t for t in c_penta.absence_search_terms)

    # (c) Coincidental single common word ("new" on page 8) did NOT trigger re-judge LLM call
    c_new = next(v for k, v in conds.items() if "new" in k.lower())
    assert c_new.status == Status.missing
    assert c_new.absence_checked is True
    # Only IEC 298 triggered an extra absence re-judge call (1 extra judge call total)
    assert rep.summary["absence_rejudge_llm_calls"] == 2  # 1 judge + 1 entailment on IEC 298


def test_absence_check_ignores_running_header_subject_synonym(tmp_path: Path, monkeypatch) -> None:
    from specproof.compliance.absence import scan_document_for_absence
    from specproof.retrieval.hybrid import HybridRetriever

    spec_file = tmp_path / "spec_hdr.txt"
    spec_file.write_text(
        "PART 2 - PRODUCTS\n"
        "2.1 GENERAL\n"
        "A. The switchgear shall be metal-clad with integrated infrared thermal monitoring.\n",
        encoding="utf-8",
    )
    pages_txt = [
        f"Metal-Clad Switchgear Technical Bulletin\nPage {i} general enclosure overview."
        for i in range(1, 7)
    ]
    sup_file = tmp_path / "sup_hdr.txt"
    sup_file.write_text("\f".join(pages_txt), encoding="utf-8")

    # Force initial retrieval to pages 1-2 only so pages 3-6 (all containing the running header) are unretrieved
    orig_search = HybridRetriever.search

    def limited_search(self, *args, **kwargs):
        res = orig_search(self, *args, **kwargs)
        kept = [(ch, sc) for ch, sc in zip(res.chunks, res.scores) if ch.page <= 2]
        if not kept:
            kept = [(ch, 0.5) for ch in self.chunks[:2]]
        res.chunks = [c for c, _ in kept]
        res.scores = [s for _, s in kept]
        return res

    monkeypatch.setattr(HybridRetriever, "search", limited_search)

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if prompt_name == "requirement_decomposition":
            t = variables["text"]
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": t,
                            "kind": "text",
                            "mandatory": True,
                            "source_span": t[:120],
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            return json.dumps(
                {
                    "status": "missing",
                    "evidence_ids": [],
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "Infrared thermal monitoring not found.",
                    "self_confidence": 0.90,
                }
            )
        return "{}"

    tracer = RunTracer(run_id="test_hdr_absence", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    rep = run_compliance(spec_file, sup_file, llm=llm, tracer=tracer, allow_transformer=False)

    cond = rep.requirements[0].conditions[0]
    assert cond.status == Status.missing
    assert cond.absence_checked is True
    assert rep.summary["absence_rejudge_llm_calls"] == 0
    assert "metal clad" not in cond.absence_search_terms
    assert "switchgear" not in cond.absence_search_terms

    # Also verify directly that a subject-synonym-only chunk with no distinguishing term is never a hit
    c_only_subj = Chunk(
        chunk_id="c-subj",
        doc_id="d1",
        doc_name="d.pdf",
        page=5,
        text="This unit uses metal clad construction.",
        raw_text="This unit uses metal clad construction.",
    )
    scan_res = scan_document_for_absence(
        cond_obj := AtomicCondition(
            condition_id="C-1",
            requirement_id="R-1",
            spec_section="2.1",
            text="The switchgear shall be UL listed and arc-resistant.",
            kind="boolean",
            mandatory=True,
            spec_citation=_make_citation("metal clad"),
        ),
        all_chunks=[c_only_subj],
        retrieved_chunks=[],
        subject_phrase="switchgear",
        subject_variants=["switchgear", "metal-clad", "metal clad"],
    )
    assert scan_res.hit_chunks == []


def test_dedupe_merges_duplicate_conditions(tmp_path: Path) -> None:
    spec_file = tmp_path / "spec_dup.txt"
    spec_file.write_text(
        "PART 2 - PRODUCTS\n"
        "2.1 RATINGS\n"
        "A. Main bus shall be 2000 A copper rated 12.5 kV.\n"
        "B. Main bus shall be 2000 A copper.\n",
        encoding="utf-8",
    )
    sup_file = tmp_path / "sup_dup.txt"
    sup_file.write_text(
        "Main bus rating is 2000 A copper at 12.5 kV.\n",
        encoding="utf-8",
    )

    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if prompt_name == "requirement_decomposition":
            t = variables["text"]
            if "12.5 kV" in t:
                return json.dumps(
                    {
                        "conditions": [
                            {
                                "text": "Main bus continuous current >= 2000 A copper",
                                "kind": "numeric",
                                "mandatory": True,
                                "attribute": "continuous_current",
                                "operator": ">=",
                                "required_value": "2000",
                                "required_unit": "A",
                                "source_span": "Main bus shall be 2000 A copper",
                            },
                            {
                                "text": "Main bus continuous current >= 2000 A copper.",
                                "kind": "numeric",
                                "mandatory": True,
                                "attribute": "continuous_current",
                                "operator": ">=",
                                "required_value": "2000",
                                "required_unit": "A",
                                "source_span": "2000 A copper",
                            },
                            {
                                "text": "System voltage class is 12.5 kV",
                                "kind": "numeric",
                                "mandatory": True,
                                "source_span": "12.5 kV",
                            },
                        ]
                    }
                )
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": "Copper main bus rated 2000 amperes",
                            "kind": "text",
                            "mandatory": True,
                            "source_span": "Main bus shall be 2000 A copper",
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            chunks_txt = variables["chunks_with_ids_and_pages"]
            e_id = "E1"
            for ln in chunks_txt.splitlines():
                if "2000 A copper" in ln and ln.startswith("[E"):
                    e_id = ln.split("]")[0].lstrip("[")
                    break
            return json.dumps(
                {
                    "status": "complies",
                    "evidence_ids": [e_id],
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "Matches 2000 A copper at 12.5 kV.",
                    "self_confidence": 0.95,
                }
            )
        if prompt_name == "entailment":
            return json.dumps({"relation": "supports", "rationale": "Exact match."})
        return "{}"

    tracer = RunTracer(run_id="test_dedupe", trace_dir=tmp_path)
    llm = LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))
    rep = run_compliance(spec_file, sup_file, llm=llm, tracer=tracer, allow_transformer=False)

    assert rep.summary["total_conditions"] == 2
    assert rep.summary["merged_duplicates_count"] == 2
    first_cond = rep.requirements[0].conditions[0]
    assert first_cond.duplicates == ["C-0002", "C-0004"]


def test_required_token_coverage_downgrades_partial_evidence() -> None:
    from specproof.compliance.verifier import verify_and_build_condition_result
    from specproof.schemas import DocumentIR, JudgeLLMOutput, PageIR

    cond = AtomicCondition(
        condition_id="C-1",
        requirement_id="R-1",
        spec_section="2.1",
        text="The switchgear shall operate on a 12,500-volt nominal, three phase, 60 Hz system.",
        kind="text",
        mandatory=True,
        spec_citation=_make_citation("12,500-volt nominal, three phase, 60 Hz"),
    )

    # Partial quote mentioning ONLY "60 Hz"
    partial_quote = "The switchgear assembly operates at 60 Hz."
    sup_doc_partial = DocumentIR(
        doc_id="sup",
        doc_name="sup.pdf",
        source_path="sup.pdf",
        file_type="pdf",
        pages=[PageIR(page_number=1, raw_text=partial_quote, normalized_text=partial_quote)],
    )
    chunk_partial = Chunk(
        chunk_id="ch-1",
        doc_id="sup",
        doc_name="sup.pdf",
        page=1,
        text=partial_quote,
        raw_text=partial_quote,
    )
    judge_ok = JudgeLLMOutput(
        status=Status.complies,
        supporting_chunk_ids=["ch-1"],
        quote=partial_quote,
        reasoning="60 Hz matches.",
        self_confidence=0.95,
    )
    res_partial, _ = verify_and_build_condition_result(
        cond, judge_ok, [chunk_partial], sup_doc_partial, enable_entailment=False
    )
    assert res_partial.status == Status.needs_human_review
    assert ReviewReason.partial_evidence in res_partial.review_reasons
    assert "12,500-volt" in res_partial.reasoning
    assert "three phase" in res_partial.reasoning

    # Full equivalent quote: 12.5 kV == 12,500-volt, 3-phase == three phase, 60 Hz == 60 Hz
    full_quote = "The switchgear assembly is rated 12.5 kV, 3-phase, 60 Hz."
    sup_doc_full = DocumentIR(
        doc_id="sup2",
        doc_name="sup2.pdf",
        source_path="sup2.pdf",
        file_type="pdf",
        pages=[PageIR(page_number=1, raw_text=full_quote, normalized_text=full_quote)],
    )
    chunk_full = Chunk(
        chunk_id="ch-2",
        doc_id="sup2",
        doc_name="sup2.pdf",
        page=1,
        text=full_quote,
        raw_text=full_quote,
    )
    judge_full = JudgeLLMOutput(
        status=Status.complies,
        supporting_chunk_ids=["ch-2"],
        quote=full_quote,
        reasoning="All electrical ratings match.",
        self_confidence=0.95,
    )
    res_full, _ = verify_and_build_condition_result(
        cond, judge_full, [chunk_full], sup_doc_full, enable_entailment=False
    )
    assert res_full.status == Status.complies
    assert ReviewReason.partial_evidence not in res_full.review_reasons







