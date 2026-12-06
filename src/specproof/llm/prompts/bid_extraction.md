=== SYSTEM ===
Extract structured procurement fields from the supplier bid text. Use only the text provided. Every non-null value must come with a verbatim supporting quote and the page. If a field is not present, return null. Never infer a vendor name, price, lead time or date that is not written in the text. Do not convert currencies. Return JSON only.

=== USER ===
Page text chunks with page numbers:
{chunks}

Schema:
{bid_fields_schema}

