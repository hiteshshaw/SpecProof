"""Deterministic generator for SYNTHETIC TEST FIXTURE PDFs (specs, bids, stress docs).

Every generated supplier document is explicitly labeled 'SYNTHETIC TEST FIXTURE'
and uses fictional vendor names and model codes. Never generates real-world claims.
"""

from __future__ import annotations

from pathlib import Path
import fitz  # PyMuPDF


def _write_pdf(path: Path, pages: list[list[str]], watermark: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for page_idx, lines in enumerate(pages, start=1):
        page = doc.new_page(width=612, height=792)
        y = 48
        if watermark:
            page.insert_text((50, 28), watermark, fontsize=9, color=(0.6, 0.1, 0.1))
        for line in lines:
            if y > 740:
                page = doc.new_page(width=612, height=792)
                if watermark:
                    page.insert_text((50, 28), watermark, fontsize=9, color=(0.6, 0.1, 0.1))
                y = 48
            # Wrap long lines cleanly
            words = line.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if len(cand) > 84:
                    page.insert_text((50, y), cur, fontsize=10)
                    y += 14
                    cur = w
                else:
                    cur = cand
            if cur:
                page.insert_text((50, y), cur, fontsize=10)
                y += 16
        page.insert_text((50, 770), f"Page {page_idx}", fontsize=8, color=(0.4, 0.4, 0.4))
    doc.save(str(path))
    doc.close()


def _write_image_only_pdf(path: Path, text_to_rasterize: str) -> None:
    """Create a PDF whose page is an embedded raster image with zero selectable text."""
    from PIL import Image, ImageDraw
    import io

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (850, 1100), color=(248, 248, 245))
    draw = ImageDraw.Draw(img)
    draw.text((60, 80), text_to_rasterize, fill=(30, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(fitz.Rect(20, 20, 590, 770), stream=buf.getvalue())
    doc.save(str(path))
    doc.close()


def generate_all(out_dir: Path | None = None) -> dict[str, Path]:
    """Generate all project-instantiated demo, test, and stress synthetic PDFs."""
    base = out_dir or (Path(__file__).resolve().parent)
    files: dict[str, Path] = {}

    # 1. Project-instantiated MV Switchgear spec (derived from UFGS 26 13 13 structure, brackets resolved)
    demo_spec = base / "demo_spec_mv_switchgear.pdf"
    _write_pdf(
        demo_spec,
        pages=[
            [
                "PROJECT SPECIFICATION - SECTION 26 13 13 (DERIVED FROM UFGS 26 13 13, BRACKETS RESOLVED)",
                "MEDIUM-VOLTAGE METAL-CLAD SWITCHGEAR (SYNTHETIC PROJECT INSTANTIATION)",
                "",
                "PART 1 - GENERAL",
                "1.1 REFERENCES",
                "IEEE C37.20.2 Metal-Clad Switchgear",
                "IEEE C37.04 Standard Rating Structure for AC High-Voltage Circuit Breakers",
                "1.2 SUBMITTALS",
                "A. Contractor shall submit certified shop drawings, wiring diagrams, and time-current coordination curves prior to fabrication.",
                "B. Manufacturer shall provide Factory Acceptance Test (FAT) reports witnessing dielectric and mechanical operation tests.",
                "1.3 WARRANTY",
                "A. Equipment shall carry a minimum warranty period of 24 months from date of commissioning.",
            ],
            [
                "PART 2 - PRODUCTS",
                "2.1 RATINGS AND CONSTRUCTION",
                "A. Rated maximum voltage shall be 15 kV, 3-phase, 60 Hz.",
                "B. Main bus rated continuous current shall be not less than 2000 A, copper busbars.",
                "C. Circuit breaker short-circuit interrupting rating shall be at least 65 kA symmetrical.",
                "D. Basic impulse level (BIL) shall be minimum 95 kV.",
                "E. Enclosure shall be NEMA 1 indoor metal-clad construction.",
                "F. Exterior finish paint should be ANSI 61 light gray.",
                "2.2 METERING AND PROTECTION",
                "A. Provide microprocessor-based protective relays with Modbus TCP Ethernet communications.",
                "B. Provide revenue-grade CT/PT digital power metering on the main incoming section.",
                "PART 3 - EXECUTION",
                "3.1 FIELD SERVICES, COMMISSIONING, AND TRAINING",
                "A. Manufacturer shall provide on-site startup and commissioning support for 3 days.",
                "B. Provide O&M manuals and one spare circuit breaker racking handle and set of fuses.",
            ],
        ],
    )
    files["demo_spec"] = demo_spec

    # 2. Synthetic Bid 1: Northwind (lowest price, 50 kA trap, excludes commissioning, FOB factory, short validity)
    b1 = base / "bid_northwind_synthetic.pdf"
    _write_pdf(
        b1,
        watermark="SYNTHETIC TEST FIXTURE - FICTIONAL VENDOR",
        pages=[
            [
                "PROPOSAL & SUBMITTAL - NORTHWIND SWITCHGEAR CO. (SYNTHETIC)",
                "Model: NW-MC15-2000 (SYNTHETIC)",
                "Date: 2026-12-01",
                "Base Bid Lump-Sum Price: $420,000 USD.",
                "Delivery Terms: FOB Factory (freight and offloading by buyer).",
                "Payment Terms: Net 30 from shipment milestones.",
                "Manufacturing Lead Time: 16 weeks from order.",
                "Quote Validity: Quote valid until 2027-01-10.",
                "Price Escalation: Firm fixed price through validity date (no escalation clause).",
            ],
            [
                "TECHNICAL COMPLIANCE SCHEDULE (NORTHWIND SWITCHGEAR CO. - SYNTHETIC)",
                "1. Rated Maximum Voltage: 15 kV, 3-phase, 60 Hz, conforms to IEEE C37.20.2.",
                "2. Main Bus Continuous Current: 2000 A silver-plated copper busbars.",
                "3. Circuit Breaker Short-Circuit Interrupting Rating: 50000 A (50 kA) symmetrical.",
                "4. Basic Lightning Impulse Level (BIL): 95 kV.",
                "5. Enclosure: NEMA 1 indoor metal-clad construction, ANSI 61 light gray.",
                "6. Protection & Metering: Microprocessor relays with Modbus TCP Ethernet; CT/PT digital power metering included.",
                "7. Warranty: 24 months from commissioning.",
                "8. Submittals & Deliverables: Certified shop drawings, wiring diagrams, FAT reports, and O&M manuals included.",
                "EXCLUSIONS AND CLARIFICATIONS:",
                "- Startup and commissioning support is explicitly excluded from base price.",
                "- Field acceptance testing (NETA/ATS) is excluded.",
                "- Spare parts package is excluded.",
            ],
        ],
    )
    files["bid_northwind"] = b1

    # 3. Synthetic Bid 2: Meridian (award-ready, meets ratings, 18w from order, silent on seismic & spares)
    b2 = base / "bid_meridian_synthetic.pdf"
    _write_pdf(
        b2,
        watermark="SYNTHETIC TEST FIXTURE - FICTIONAL VENDOR",
        pages=[
            [
                "QUOTATION - MERIDIAN ELECTRICAL MFG. (SYNTHETIC)",
                "Model: MRD-15MC-65 (SYNTHETIC)",
                "Base Bid Total Price: $445,000 USD.",
                "Delivery Terms: Delivered to Site (DDP jobsite, offloading by contractor).",
                "Payment Terms: 20% on submittal approval, 80% on delivery.",
                "Lead Time: 18 weeks from order.",
                "Quote Valid Until: 2027-03-01.",
                "Escalation: Firm fixed price; no escalation clause.",
            ],
            [
                "TECHNICAL DATA & SCOPE OF SUPPLY (MERIDIAN ELECTRICAL MFG. - SYNTHETIC)",
                "Rated Maximum Voltage: 15 kV, 60 Hz, 3-phase per IEEE C37.20.2.",
                "Main Bus Continuous Current: 2000 A bare copper busbars.",
                "Short-Circuit Interrupting Rating: 65 kA symmetrical.",
                "Basic Impulse Level (BIL): 95 kV.",
                "Enclosure Construction: NEMA 1 indoor metal-clad switchgear (standard manufacturer beige finish).",
                "Protection & Communications: Microprocessor protective relays with Modbus TCP Ethernet interface.",
                "Metering: Revenue-grade CT/PT digital power meter on main incoming breaker.",
                "Testing & Submittals: Shop drawings, coordination curves, witnessed FAT reports, and O&M manuals included.",
                "Field Services: On-site startup and commissioning support (3 days) included in base scope.",
                "Warranty: 24 months from date of commissioning.",
                "Clarification: Offloading and rigging at site by installing contractor.",
            ],
        ],
    )
    files["bid_meridian"] = b2

    # 4. Synthetic Bid 3: ArcGuard (conflicting 2000 A vs 1600 A trap, 26w from approved submittals, escalation)
    b3 = base / "bid_arcguard_synthetic.pdf"
    _write_pdf(
        b3,
        watermark="SYNTHETIC TEST FIXTURE - FICTIONAL VENDOR",
        pages=[
            [
                "COMMERCIAL PROPOSAL - ARCGUARD POWER SYSTEMS (SYNTHETIC)",
                "Model: AG-MV15 (SYNTHETIC)",
                "Base Bid Price: $435,000 USD.",
                "Alternate 1: Add $18,000 for factory witness testing.",
                "Delivery Terms: Delivered to Site.",
                "Lead Time: 26 weeks from approved submittals.",
                "Quote Valid Until: 2027-02-20.",
                "Price Escalation Clause: Pricing is subject to copper and electrical steel index escalation at time of fabrication.",
            ],
            [
                "TECHNICAL SUMMARY (ARCGUARD POWER SYSTEMS - SYNTHETIC)",
                "Narrative Summary: Main bus continuous current is 2000 A at 15 kV, 60 Hz, 65 kA interrupting, 95 kV BIL.",
                "Enclosure is NEMA 1 indoor metal-clad. Protective relays with Modbus TCP and CT/PT metering included.",
                "Shop drawings and O&M manuals included. Startup and commissioning support included (3 days).",
                "Warranty: 24 months from commissioning.",
                "NOTE: Ratings table on Page 3 governs in case of discrepancy.",
            ],
            [
                "DETAILED RATINGS TABLE (ARCGUARD POWER SYSTEMS - SYNTHETIC)",
                "Parameter | Offered Rating",
                "Rated Maximum Voltage | 15 kV",
                "Main Bus Continuous Current | 1600 A",
                "Short-Circuit Interrupting Rating | 65 kA",
                "Basic Impulse Level (BIL) | 95 kV",
            ],
        ],
    )
    files["bid_arcguard"] = b3

    # 5. Held-out TEST spec & supplier (unseen during dev tuning: 38 kV / 1200 A / NEMA 3R pad-mounted)
    test_spec = base / "test_spec_padmount_switchgear.pdf"
    _write_pdf(
        test_spec,
        pages=[
            [
                "HELD-OUT TEST SPEC - SECTION 26 13 00 (SYNTHETIC TEST FIXTURE)",
                "PAD-MOUNTED MEDIUM-VOLTAGE SWITCHGEAR",
                "PART 2 - PRODUCTS",
                "2.1 RATINGS",
                "A. Rated maximum voltage shall be 38 kV, 60 Hz.",
                "B. Continuous busbar current shall be at least 1200 A.",
                "C. Short-circuit withstand rating shall be at least 40 kA symmetrical.",
                "D. Basic impulse level (BIL) shall be minimum 150 kV.",
                "E. Enclosure shall be NEMA 3R outdoor tamper-resistant stainless steel.",
                "F. Equipment finish color may be Munsell green.",
                "2.2 DELIVERABLES",
                "A. Manufacturer shall submit seismic shake-table certification reports.",
                "B. Provide O&M manuals and certified factory test reports.",
            ]
        ],
    )
    files["test_spec"] = test_spec

    test_sup = base / "test_bid_cascade_synthetic.pdf"
    _write_pdf(
        test_sup,
        watermark="SYNTHETIC TEST FIXTURE - FICTIONAL VENDOR",
        pages=[
            [
                "SUBMITTAL - CASCADE GRID EQUIPMENT (SYNTHETIC)",
                "Model: CGE-38PM (SYNTHETIC)",
                "1. Rated maximum voltage: 38000 V (38 kV), 60 Hz.",
                "2. Continuous current rating: 1200 A.",
                "3. Short-circuit withstand rating: 25 kA symmetrical.",
                "4. Basic impulse level (BIL): 150 kV.",
                "5. Enclosure: NEMA 1 indoor painted carbon steel enclosure.",
                "6. Documentation: Certified factory test reports included. O&M manuals are excluded.",
                "7. Seismic: Equivalent to IBC seismic standards (no shake-table test report available).",
            ]
        ],
    )
    files["test_supplier"] = test_sup

    # 6. Stress fixtures
    stress_scan = base / "stress_scanned_page.pdf"
    _write_image_only_pdf(
        stress_scan,
        "SYNTHETIC SCANNED SUBMITTAL\nContinuous Current: 2000 A\nShort Circuit: 65 kA\n(No OCR layer)",
    )
    files["stress_scan"] = stress_scan

    stress_irrel = base / "stress_irrelevant_hvac.pdf"
    _write_pdf(
        stress_irrel,
        watermark="SYNTHETIC TEST FIXTURE - IRRELEVANT DOCUMENT",
        pages=[
            [
                "CHILLED WATER PLANT SUBMITTAL - GLACIER HVAC SYSTEMS (SYNTHETIC)",
                "Model: GH-500-CHILLER (SYNTHETIC)",
                "Cooling Capacity: 500 Tons at 44 degF leaving chilled water temperature.",
                "Refrigerant: R-1234ze low-GWP centrifugal compressor.",
                "Condenser Water Flow: 1500 GPM, 85 degF entering.",
            ]
        ],
    )
    files["stress_irrelevant"] = stress_irrel

    stress_guide = base / "stress_guide_spec_notes.pdf"
    _write_pdf(
        stress_guide,
        pages=[
            [
                "PART 2 - PRODUCTS",
                "***** SPEC WRITER NOTE: Choose voltage rating below *****",
                "NOTE TO SPECIFIER: Coordinate with utility.",
                "********************************************************",
                "2.1 SWITCHGEAR",
                "A. Rated maximum voltage shall be [15 kV][38 kV].",
                "B. Continuous current shall be 2000 A.",
            ]
        ],
    )
    files["stress_guide"] = stress_guide

    return files


if __name__ == "__main__":
    out = generate_all()
    for k, p in out.items():
        print(f"Generated {k}: {p}")

