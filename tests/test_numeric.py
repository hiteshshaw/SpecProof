"""Unit tests for numeric extraction, unit conversions (pint), and conflict detection."""

from __future__ import annotations

from specproof.numeric.compare import compare_quantities, evaluate_numeric_condition
from specproof.numeric.extract import extract_candidates_for_condition
from specproof.schemas import Chunk


def test_unit_conversions_ka_to_a_and_weeks_to_days() -> None:
    ok_ka, _ = compare_quantities(65000, "A", ">=", 65, "kA")
    assert ok_ka is True

    fail_ka, _ = compare_quantities(50000, "A", ">=", 65, "kA")
    assert fail_ka is False

    ok_kv, _ = compare_quantities(15000, "V", "==", 15, "kV")
    assert ok_kv is True

    ok_weeks, _ = compare_quantities(140, "days", "<=", 22, "weeks")
    assert ok_weeks is True

    fail_weeks, _ = compare_quantities(28, "weeks", "<=", 180, "days")
    assert fail_weeks is False


def test_extract_and_detect_conflicting_numbers() -> None:
    c1 = Chunk(
        chunk_id="s:1:0",
        doc_id="s",
        doc_name="bid.pdf",
        page=1,
        text="Summary: Main busbar continuous current rating is 2000 A.",
        raw_text="Summary: Main busbar continuous current rating is 2000 A.",
    )
    c2 = Chunk(
        chunk_id="s:3:0",
        doc_id="s",
        doc_name="bid.pdf",
        page=3,
        is_table=True,
        text="| Continuous Current | 1600 A |",
        raw_text="| Continuous Current | 1600 A |",
    )
    cands = extract_candidates_for_condition(
        [c1, c2],
        "Rated continuous current shall be 2000 A.",
        attribute_hint="continuous_current",
    )
    res = evaluate_numeric_condition("2000", "A", ">=", cands)
    assert res.result == "indeterminate"
    assert res.conflicting is True


def test_extract_and_verify_violation_across_units() -> None:
    c1 = Chunk(
        chunk_id="s:2:0",
        doc_id="s",
        doc_name="bid.pdf",
        page=2,
        text="Circuit breaker interrupting rating is 50000 A at 15 kV.",
        raw_text="Circuit breaker interrupting rating is 50000 A at 15 kV.",
    )
    cands = extract_candidates_for_condition(
        [c1],
        "Short-circuit interrupting rating shall be at least 65 kA.",
        attribute_hint="short_circuit_rating",
    )
    res = evaluate_numeric_condition("65", "kA", ">=", cands)
    assert res.result == "violated"
    assert res.found_value == "50000"
    assert res.found_unit == "A"

