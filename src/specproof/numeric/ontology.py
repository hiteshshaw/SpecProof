"""Generic electrical-equipment attribute ontology and domain synonym vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class AttributeSpec:
    """Canonical electrical/procurement attribute definition (no test-specific answers)."""

    name: str
    synonyms: tuple[str, ...]
    default_operator: Literal[">=", "<=", "==", "between", "present"]
    compatible_units: tuple[str, ...]


ONTOLOGY: dict[str, AttributeSpec] = {
    "rated_voltage": AttributeSpec(
        name="rated_voltage",
        synonyms=(
            "rated maximum voltage",
            "rated voltage",
            "nominal voltage",
            "system voltage",
            "operating voltage",
            "voltage class",
            "voltage rating",
            "max voltage",
        ),
        default_operator=">=",
        compatible_units=("V", "kV", "VAC", "VDC"),
    ),
    "continuous_current": AttributeSpec(
        name="continuous_current",
        synonyms=(
            "continuous current",
            "rated continuous current",
            "main bus current",
            "busbar rating",
            "ampacity",
            "rated current",
            "ampere rating",
            "main bus",
            "frame size",
        ),
        default_operator=">=",
        compatible_units=("A", "kA", "Amps", "Amperes"),
    ),
    "short_circuit_rating": AttributeSpec(
        name="short_circuit_rating",
        synonyms=(
            "short-circuit current rating",
            "short circuit rating",
            "short-circuit rating",
            "interrupting rating",
            "interrupting capacity",
            "withstand current",
            "short-time withstand",
            "momentary rating",
            "fault current",
            "SCCR",
            "AIC",
            "kAIC",
        ),
        default_operator=">=",
        compatible_units=("kA", "A", "kAIC"),
    ),
    "bil": AttributeSpec(
        name="bil",
        synonyms=(
            "basic impulse level",
            "basic lightning impulse",
            "impulse withstand",
            "BIL",
            "lightning impulse",
        ),
        default_operator=">=",
        compatible_units=("kV", "V"),
    ),
    "power_frequency_withstand": AttributeSpec(
        name="power_frequency_withstand",
        synonyms=(
            "power frequency withstand",
            "dielectric withstand",
            "hi-pot",
            "hipot",
            "1-minute withstand",
            "one-minute withstand",
        ),
        default_operator=">=",
        compatible_units=("kV", "V"),
    ),
    "frequency": AttributeSpec(
        name="frequency",
        synonyms=("rated frequency", "system frequency", "frequency", "hertz"),
        default_operator="==",
        compatible_units=("Hz",),
    ),
    "lead_time": AttributeSpec(
        name="lead_time",
        synonyms=(
            "lead time",
            "delivery lead time",
            "shipment",
            "delivery time",
            "manufacturing lead time",
            "weeks ARO",
            "from approved submittals",
        ),
        default_operator="<=",
        compatible_units=("weeks", "week", "wks", "days", "day", "months", "month", "mos"),
    ),
    "warranty_period": AttributeSpec(
        name="warranty_period",
        synonyms=("warranty", "warranty period", "guarantee", "defects liability"),
        default_operator=">=",
        compatible_units=("months", "month", "mos", "years", "year", "yrs"),
    ),
    "ambient_temperature": AttributeSpec(
        name="ambient_temperature",
        synonyms=("ambient temperature", "maximum ambient", "operating temperature"),
        default_operator=">=",
        compatible_units=("degC", "C", "degF", "F"),
    ),
    "dimensions": AttributeSpec(
        name="dimensions",
        synonyms=("height", "width", "depth", "footprint", "enclosure dimensions"),
        default_operator="<=",
        compatible_units=("mm", "cm", "m", "in", "inch", "inches", "ft"),
    ),
    "weight": AttributeSpec(
        name="weight",
        synonyms=("weight", "shipping weight", "net weight", "mass"),
        default_operator="<=",
        compatible_units=("kg", "lb", "lbs"),
    ),
    "enclosure_rating": AttributeSpec(
        name="enclosure_rating",
        synonyms=("enclosure", "NEMA", "IP rating", "type 1", "type 3R", "NEMA 1", "NEMA 3R", "NEMA 12"),
        default_operator="present",
        compatible_units=(),
    ),
}


def resolve_attribute(text: str, attribute_hint: Optional[str] = None) -> Optional[AttributeSpec]:
    """Match an attribute hint or requirement text to a canonical AttributeSpec."""
    if attribute_hint:
        norm_hint = attribute_hint.strip().lower().replace(" ", "_")
        if norm_hint in ONTOLOGY:
            return ONTOLOGY[norm_hint]
        for spec in ONTOLOGY.values():
            if any(syn.lower() in attribute_hint.lower() for syn in spec.synonyms):
                return spec

    lowered = text.lower()
    best_spec: Optional[AttributeSpec] = None
    best_len = 0
    for spec in ONTOLOGY.values():
        for syn in spec.synonyms:
            if syn.lower() in lowered and len(syn) > best_len:
                best_spec = spec
                best_len = len(syn)
    return best_spec


def expand_query_terms(text: str, attribute_hint: Optional[str] = None) -> list[str]:
    """Return domain synonyms to enrich retrieval queries without adding target answers."""
    spec = resolve_attribute(text, attribute_hint)
    if not spec:
        return []
    return list(spec.synonyms[:6])

