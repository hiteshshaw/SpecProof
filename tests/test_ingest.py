"""Unit tests for document ingestion, chunking, and CSI spec parsing."""

from __future__ import annotations

from pathlib import Path

from specproof.ingest.chunker import chunk_document
from specproof.ingest.loaders import load_document, normalize_text
from specproof.ingest.spec_parser import parse_spec


def test_normalize_text_dehyphenates_and_collapses() -> None:
    raw = "Medium-voltage switch-\ngear continuous cur-\nrent   shall be   2000 A."
    assert normalize_text(raw) == "Medium-voltage switchgear continuous current shall be 2000 A."


def test_txt_load_chunk_and_spec_parser(tmp_path: Path) -> None:
    spec_text = (
        "PART 1 - GENERAL\n"
        "1.1 REFERENCES\n"
        "IEEE C37.20.2 Metal-Clad Switchgear\n"
        "***** SPEC WRITER NOTE: Select voltage below *****\n"
        "NOTE TO SPECIFIER: Delete unused option.\n"
        "**************************************************\n"
        "PART 2 - PRODUCTS\n"
        "2.1 RATINGS\n"
        "A. Rated maximum voltage shall be [15 kV][5 kV].\n"
        "B. Rated continuous current shall be 2000 A.\n"
        "C. Enclosure finish should be ANSI 61 gray.\n"
    )
    p = tmp_path / "sample_spec.txt"
    p.write_text(spec_text, encoding="utf-8")

    doc = load_document(p)
    assert doc.file_type == "txt"
    assert len(doc.pages) == 1

    chunks = chunk_document(doc, target_words=40, overlap_words=10)
    assert len(chunks) >= 1
    assert all(c.page == 1 for c in chunks)

    paragraphs, warnings = parse_spec(doc)
    texts = [para.text for para in paragraphs]
    # Editor notes must not survive into requirements
    assert not any("SPEC WRITER NOTE" in t for t in texts)
    assert not any("Delete unused option" in t for t in texts)

    # Reference line should be tagged as reference list
    ref_paras = [para for para in paragraphs if para.is_reference_list]
    assert len(ref_paras) == 1

    # Placeholder detected on 2.1 A
    p_voltage = [para for para in paragraphs if "Rated maximum voltage" in para.text][0]
    assert p_voltage.has_unresolved_placeholder is True
    assert p_voltage.modality == "shall"

    # Modality: shall vs should
    p_current = [para for para in paragraphs if "2000 A" in para.text][0]
    assert p_current.modality == "shall"
    p_finish = [para for para in paragraphs if "ANSI 61" in para.text][0]
    assert p_finish.modality == "should"
    assert any("unresolved bracketed placeholders" in w for w in warnings)


def test_pdf_loader_roundtrip(tmp_path: Path) -> None:
    import fitz

    pdf_path = tmp_path / "mini_spec.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "PART 2 - PRODUCTS\n2.1 SWITCHGEAR\nA. Nominal voltage shall be 13.8 kV.")
    doc.save(str(pdf_path))
    doc.close()

    loaded = load_document(pdf_path, enable_ocr_fallback=False)
    assert loaded.file_type == "pdf"
    assert len(loaded.pages) == 1
    assert "13.8 kV" in loaded.pages[0].normalized_text


def test_part_colons_running_headers_and_imperative_verbs() -> None:
    from specproof.schemas import DocumentIR, PageIR

    doc = DocumentIR(
        doc_id="d_hdr",
        doc_name="real_like.pdf",
        source_path="real_like.pdf",
        file_type="pdf",
        pages=[
            PageIR(
                page_number=1,
                raw_text=(
                    "ACME UNIVERSITY STANDARDS\n"
                    "PART 1: GENERAL\n"
                    "1.01 Scope\n"
                    "A. This standard describes general preferences.\n"
                    "PART 2: PRODUCTS\n"
                    "A. Design and construct switchgear per ANSI C37.20.2.\n"
                    "April - 2019 Switchgear 26 13 13-1\n"
                ),
                normalized_text="",
            ),
            PageIR(
                page_number=2,
                raw_text=(
                    "ACME UNIVERSITY STANDARDS\n"
                    "PART 3: EXECUTION\n"
                    "A. Install switchgear on a 4-inch concrete pad.\n"
                    "B. Label all compartments with arc-flash warnings.\n"
                    "April - 2019 Switchgear 26 13 13-2\n"
                ),
                normalized_text="",
            ),
        ],
    )
    paras, warnings = parse_spec(doc)
    texts = [p.text for p in paras]
    assert not any("ACME UNIVERSITY STANDARDS" in t for t in texts)
    assert not any("April - 2019" in t for t in texts)
    assert any("repeated running header/footer" in w for w in warnings)

    p_design = next(p for p in paras if "Design and construct" in p.text)
    assert p_design.modality == "shall"
    assert p_design.part == "PART 2: PRODUCTS"

    p_install = next(p for p in paras if "Install switchgear" in p.text)
    assert p_install.modality == "shall"
    assert p_install.part == "PART 3: EXECUTION"

    p_label = next(p for p in paras if "Label all compartments" in p.text)
    assert p_label.modality == "shall"


def test_multicolumn_pdf_does_not_interleave_columns(tmp_path: Path) -> None:
    import fitz

    pdf_path = tmp_path / "two_col.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    # Left column at x=50..240, y=100..150
    page.insert_textbox(
        fitz.Rect(50, 100, 240, 160),
        "All buses are fabricated from 100% conductivity copper.",
        fontsize=10,
    )
    # Right column at x=350..550, same y=100..150
    page.insert_textbox(
        fitz.Rect(350, 100, 550, 160),
        "Lug Pads and Conduit Chimneys are located on the rear wall.",
        fontsize=10,
    )
    doc.save(str(pdf_path))
    doc.close()

    loaded = load_document(pdf_path, enable_ocr_fallback=False)
    norm = loaded.pages[0].normalized_text
    assert "All buses are fabricated from 100% conductivity copper." in norm
    assert "Lug Pads" not in norm.split("conductivity copper.")[0]

    chunks = chunk_document(loaded)
    assert any("All buses are fabricated from 100% conductivity copper." in c.text for c in chunks)



