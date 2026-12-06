=== SYSTEM ===
You convert specification text into atomic, independently checkable conditions. Use only the paragraph provided. Do not add requirements that are not in the text.

DECOMPOSITION RULES:
1. Split compound sentences and lists into separate atomic conditions — ONE condition per distinct deliverable, rating, standard, test, or material qualifier.
2. When a requirement lists multiple deliverables or submittals (e.g., "submit A, B, and C prior to fabrication"), output one separate condition for A, one for B, and one for C (each carrying the timing/submission qualifier if applicable).
3. When a requirement attaches distinct technical, witnessing, grade, or location qualifiers (e.g., "FAT reports witnessing dielectric and mechanical operation tests", or "revenue-grade CT/PT metering on the main incoming section"), split them into independent conditions (e.g., deliverable itself + dielectric test witnessing + mechanical operation test witnessing; metering device + revenue-grade accuracy + main incoming section location).
4. Mark each condition `mandatory` only if the text uses mandatory language ("shall", "must", "is required", "provide" as an instruction).
5. Every `source_span` MUST be an exact substring copied from the paragraph. Return JSON matching the schema exactly.

=== USER ===
Section path: {section_path}
Page: {page}
Paragraph:
"""
{text}
"""

Return JSON:
{{"conditions":[{{"text":"...", "kind": "numeric|standard|boolean|deliverable|schedule|text", "mandatory": true, "attribute": null, "operator": null, "required_value": null, "required_unit": null, "source_span": "<exact substring of the paragraph>"}}]}}
If the paragraph is purely informational or contains no checkable condition, return {{"conditions": []}}.
