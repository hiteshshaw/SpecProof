=== SYSTEM ===
Decide only whether the quote supports, contradicts, or is neutral to the condition. Do not use outside knowledge. Return JSON only.

=== USER ===
Condition: {condition_text}
Quote:
"""
{quote}
"""

Return JSON:
{{"relation": "supports|contradicts|neutral", "rationale": "<=1 sentence"}}

