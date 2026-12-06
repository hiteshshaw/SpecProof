"""Deterministic pint-based numeric and unit comparison engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import pint

from specproof.numeric.extract import NumericCandidate, _canonicalize_unit_token, extract_candidates_from_text

UREG = pint.UnitRegistry()
# Define procurement & electrical aliases safely
try:
    UREG.define("percent = 0.01 * dimensionless = %")
except Exception:
    pass


@dataclass
class NumericComparisonResult:
    """Structured deterministic comparison output (never computed by LLM)."""

    result: Literal["satisfied", "violated", "indeterminate"]
    details: str
    arithmetic: str
    required_value: Optional[str] = None
    required_unit: Optional[str] = None
    found_value: Optional[str] = None
    found_unit: Optional[str] = None
    supporting_chunk_ids: list[str] = field(default_factory=list)
    conflicting: bool = False


def to_quantity(value: float, unit: str) -> pint.Quantity:
    """Convert numeric value + unit token into a pint Quantity."""
    canon = _canonicalize_unit_token(unit)
    if canon == "%":
        return UREG.Quantity(value, "percent")
    return UREG.Quantity(value, canon)


def compare_quantities(
    found_val: float,
    found_unit: str,
    operator: str,
    req_val: float,
    req_unit: str,
    req_high: Optional[float] = None,
    rel_tol: float = 1e-4,
) -> tuple[bool, str]:
    """Compare two physical quantities in code using pint unit conversion."""
    q_found = to_quantity(found_val, found_unit)
    q_req = to_quantity(req_val, req_unit)
    q_found_conv = q_found.to(q_req.units)
    f_mag = float(q_found_conv.magnitude)
    r_mag = float(q_req.magnitude)

    if operator == ">=":
        ok = f_mag >= r_mag * (1.0 - rel_tol)
        arith = f"{found_val:g} {found_unit} (= {f_mag:g} {q_req.units}) >= {r_mag:g} {q_req.units} -> {ok}"
        return ok, arith
    if operator == "<=":
        ok = f_mag <= r_mag * (1.0 + rel_tol)
        arith = f"{found_val:g} {found_unit} (= {f_mag:g} {q_req.units}) <= {r_mag:g} {q_req.units} -> {ok}"
        return ok, arith
    if operator == "==":
        denom = max(abs(r_mag), 1e-9)
        ok = abs(f_mag - r_mag) / denom <= rel_tol
        arith = f"{found_val:g} {found_unit} (= {f_mag:g} {q_req.units}) == {r_mag:g} {q_req.units} -> {ok}"
        return ok, arith
    if operator == "between" and req_high is not None:
        q_hi = to_quantity(req_high, req_unit)
        hi_mag = float(q_hi.magnitude)
        ok = (r_mag * (1.0 - rel_tol)) <= f_mag <= (hi_mag * (1.0 + rel_tol))
        arith = (
            f"{found_val:g} {found_unit} (= {f_mag:g} {q_req.units}) in "
            f"[{r_mag:g}, {hi_mag:g}] {q_req.units} -> {ok}"
        )
        return ok, arith

    raise ValueError(f"Unsupported operator '{operator}' for numeric comparison.")


def _parse_required(required_value: str, required_unit: Optional[str]) -> Optional[tuple[float, Optional[float], str]]:
    """Parse required value string (e.g. '2000', '15-38', '2000 A') into (val, hi, unit)."""
    cands = extract_candidates_from_text(
        f"{required_value} {required_unit or ''}".strip(),
        chunk_id="req",
        page=1,
    )
    if cands:
        c = cands[0]
        return c.value, c.high_value, c.unit
    try:
        v = float(required_value.replace(",", "").strip())
        if required_unit:
            return v, None, _canonicalize_unit_token(required_unit)
    except ValueError:
        pass
    return None


def evaluate_numeric_condition(
    required_value: Optional[str],
    required_unit: Optional[str],
    operator: Optional[str],
    candidates: list[NumericCandidate],
) -> NumericComparisonResult:
    """Deterministically evaluate extracted supplier candidates against a spec numeric requirement."""
    if not required_value or not candidates:
        return NumericComparisonResult(
            result="indeterminate",
            details="Insufficient numeric values extracted for deterministic comparison.",
            arithmetic="N/A",
            required_value=required_value,
            required_unit=required_unit,
        )

    parsed_req = _parse_required(required_value, required_unit)
    if parsed_req is None:
        return NumericComparisonResult(
            result="indeterminate",
            details=f"Could not parse required value/unit: '{required_value} {required_unit or ''}'.",
            arithmetic="N/A",
            required_value=required_value,
            required_unit=required_unit,
        )

    req_val, req_hi, req_unit = parsed_req
    op = operator or (">=" if req_hi is None else "between")
    if op == "present":
        op = ">="

    # Filter candidates convertible to req_unit
    compatible: list[tuple[NumericCandidate, float]] = []
    for c in candidates:
        try:
            q_cand = to_quantity(c.value, c.unit)
            q_req = to_quantity(req_val, req_unit)
            conv_val = float(q_cand.to(q_req.units).magnitude)
            compatible.append((c, conv_val))
        except Exception:
            continue

    if not compatible:
        return NumericComparisonResult(
            result="indeterminate",
            details=f"No extracted candidate had unit compatible with '{req_unit}'.",
            arithmetic="N/A",
            required_value=str(req_val),
            required_unit=req_unit,
        )

    # Check if multiple distinct values conflict (e.g. table says 1600 A, narrative says 2000 A)
    distinct_mags = {round(mag, 4) for _, mag in compatible}
    if len(distinct_mags) > 1:
        # Check whether some satisfy and some violate -> definite conflict!
        outcomes = set()
        arith_list = []
        for c, _ in compatible:
            ok, arith = compare_quantities(c.value, c.unit, op, req_val, req_unit, req_hi)
            outcomes.add(ok)
            arith_list.append(f"[{c.chunk_id}] {arith}")
        if len(outcomes) > 1:
            return NumericComparisonResult(
                result="indeterminate",
                details=(
                    f"Conflicting numeric values found across supplier text "
                    f"({', '.join(f'{c.value:g} {c.unit}' for c, _ in compatible[:4])})."
                ),
                arithmetic=" | ".join(arith_list[:4]),
                required_value=str(req_val),
                required_unit=req_unit,
                supporting_chunk_ids=[c.chunk_id for c, _ in compatible],
                conflicting=True,
            )

    best_cand, _ = compatible[0]
    ok, arith = compare_quantities(best_cand.value, best_cand.unit, op, req_val, req_unit, req_hi)
    return NumericComparisonResult(
        result="satisfied" if ok else "violated",
        details=f"Deterministic unit comparison: {arith}",
        arithmetic=arith,
        required_value=str(req_val),
        required_unit=req_unit,
        found_value=f"{best_cand.value:g}",
        found_unit=best_cand.unit,
        supporting_chunk_ids=[best_cand.chunk_id],
        conflicting=False,
    )

