"""Generic switchgear-package scope checklist merged with spec deliverables."""

from __future__ import annotations

from typing import Any

from specproof.schemas import SpecRequirement

GENERIC_SWITCHGEAR_SCOPE: list[dict[str, Any]] = [
    {
        "id": "design_submittals",
        "label": "Design Drawings & Engineering Submittals",
        "keywords": ("submittal", "shop drawing", "wiring diagram", "approval drawing"),
        "evidence_hints": (
            "shop drawing", "shop drawings", "wiring diagram", "wiring diagrams",
            "approval drawing", "submittals", "coordination curves", "time-current curves",
        ),
    },
    {
        "id": "factory_acceptance_test",
        "label": "Factory Acceptance Testing (FAT)",
        "keywords": ("factory test", "factory acceptance", "fat", "witness test"),
        "evidence_hints": (
            "factory acceptance", "factory test", "fat reports", "witness test",
            "factory witness testing", "dielectric test",
        ),
    },
    {
        "id": "delivery_freight",
        "label": "Delivery to Site / Freight",
        "keywords": ("freight", "delivery", "fob", "shipping", "delivered to site"),
        "evidence_hints": (
            "freight", "fob factory", "delivered to site", "ddp", "cif", "shipping",
        ),
    },
    {
        "id": "offloading_setting",
        "label": "Offloading & Setting in Place",
        "keywords": ("offload", "rigging", "unloading", "setting in place", "crane"),
        "evidence_hints": (
            "offloading", "offload", "rigging", "unloading", "setting in place", "crane",
        ),
    },
    {
        "id": "field_assembly",
        "label": "Field Assembly & Bus Splicing",
        "keywords": ("field assembly", "splicing", "shipping split", "interconnection"),
        "evidence_hints": (
            "field assembly", "bus splicing", "shipping split", "field erection",
        ),
    },
    {
        "id": "commissioning_startup",
        "label": "Startup & Commissioning Support",
        "keywords": ("commissioning", "startup", "start-up", "energization"),
        "evidence_hints": (
            "commissioning", "startup", "start-up", "energization", "field service", "on-site startup",
        ),
    },
    {
        "id": "field_acceptance_test",
        "label": "Field Acceptance Testing (NETA/ATS)",
        "keywords": ("field test", "neta", "site acceptance", "ats"),
        "evidence_hints": (
            "field acceptance", "neta", "ats", "site acceptance", "field test", "megger", "hi-pot",
        ),
    },
    {
        "id": "training",
        "label": "Owner / Operator Training",
        "keywords": ("training", "instruction", "operator training"),
        "evidence_hints": (
            "training", "operator training", "on-site instruction", "maintenance training",
        ),
    },
    {
        "id": "spare_parts",
        "label": "Spare Parts Package",
        "keywords": ("spare part", "spares", "recommended spares", "maintenance kit"),
        "evidence_hints": (
            "spare parts", "spares", "racking handle", "spare fuse", "fuses", "maintenance kit",
        ),
    },
    {
        "id": "om_manuals",
        "label": "O&M Documentation & As-Builts",
        "keywords": ("o&m", "operation and maintenance", "manual", "as-built"),
        "evidence_hints": (
            "o&m", "o&m manuals", "operation and maintenance", "as-built", "as built",
        ),
    },
    {
        "id": "warranty",
        "label": "Equipment Warranty Terms",
        "keywords": ("warranty", "guarantee", "defect"),
        "evidence_hints": (
            "warranty", "warranties", "guarantee", "months from commissioning", "defects in material",
        ),
    },
    {
        "id": "ct_pt_metering",
        "label": "CT/PT Revenue or Power Metering",
        "keywords": ("metering", "power meter", "ct", "pt", "current transformer", "potential transformer"),
        "evidence_hints": (
            "metering", "power meter", "revenue-grade", "ct/pt", "current transformer", "potential transformer",
        ),
    },
    {
        "id": "protection_relays",
        "label": "Protection Relays & Relay Settings",
        "keywords": ("relay", "protective relay", "relay setting", "coordination"),
        "evidence_hints": (
            "relay", "relays", "protective relay", "protective relays", "microprocessor relay", "relay setting",
        ),
    },
    {
        "id": "controls_comms",
        "label": "Controls, SCADA & Communications Interface",
        "keywords": ("scada", "modbus", "ethernet", "communications", "controls interface"),
        "evidence_hints": (
            "modbus", "modbus tcp", "dnp3", "iec 61850", "ethernet", "scada",
            "communications", "comms", "rs-485", "bacnet", "profibus", "tcp/ip",
        ),
    },
    {
        "id": "arc_flash_labeling",
        "label": "Nameplates & Arc-Flash Labeling",
        "keywords": ("arc flash", "arc-flash", "label", "nameplate"),
        "evidence_hints": (
            "arc flash", "arc-flash", "nameplate", "nameplates", "warning label", "hazard label",
        ),
    },
    {
        "id": "seismic_cert",
        "label": "Seismic / Special Certifications",
        "keywords": ("seismic", "ibc", "oshpd", "shake table"),
        "evidence_hints": (
            "seismic", "ibc", "oshpd", "shake table", "asce 7", "cbc",
        ),
    },
]


def build_scope_items(requirements: list[SpecRequirement]) -> list[dict[str, Any]]:
    """Build combined scope checklist prioritizing spec-derived items over generic prompts."""
    items: list[dict[str, Any]] = []
    matched_generic_ids: set[str] = set()

    # Map spec deliverable/scope requirements to checklist items or add spec-specific items
    for req in requirements:
        low = req.text.lower()
        matched_any = False
        for g in GENERIC_SWITCHGEAR_SCOPE:
            if any(kw in low for kw in g["keywords"]):
                matched_any = True
                if g["id"] not in matched_generic_ids:
                    matched_generic_ids.add(g["id"])
                    hints = list(dict.fromkeys(list(g["keywords"]) + list(g.get("evidence_hints", ()))))
                    items.append(
                        {
                            "id": g["id"],
                            "label": g["label"],
                            "source": f"spec ({req.spec_section})",
                            "spec_requirement_id": req.requirement_id,
                            "query": f"{g['label']} {' '.join(g['keywords'][:4])}",
                            "evidence_hints": hints,
                        }
                    )
        if not matched_any and any(c.kind == "deliverable" for c in req.conditions):
            item_id = f"spec_{req.requirement_id.lower()}"
            items.append(
                {
                    "id": item_id,
                    "label": req.text[:90],
                    "source": f"spec ({req.spec_section})",
                    "spec_requirement_id": req.requirement_id,
                    "query": req.text[:160],
                    "evidence_hints": [],
                }
            )

    # Append remaining generic switchgear checklist items as estimator prompts
    for g in GENERIC_SWITCHGEAR_SCOPE:
        if g["id"] not in matched_generic_ids:
            hints = list(dict.fromkeys(list(g["keywords"]) + list(g.get("evidence_hints", ()))))
            items.append(
                {
                    "id": g["id"],
                    "label": g["label"],
                    "source": "generic_checklist",
                    "spec_requirement_id": None,
                    "query": f"{g['label']} {' '.join(g['keywords'][:4])}",
                    "evidence_hints": hints,
                }
            )

    return items

