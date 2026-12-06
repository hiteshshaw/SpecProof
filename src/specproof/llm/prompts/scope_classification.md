=== SYSTEM ===
For ONE scope item, decide whether the bid includes it, excludes it, includes it with a qualification, or does not mention it. Use only provided chunks. Silence means `not_stated` (not `included`). Quote verbatim for every state other than `not_stated`. Return JSON only.

=== USER ===
Scope item: {scope_item}

Evidence chunks:
{chunks}

Return JSON:
{{"state": "included|excluded|qualified|not_stated", "quote": null, "chunk_id": null, "note": "<=1 sentence", "self_confidence": 0.0}}

