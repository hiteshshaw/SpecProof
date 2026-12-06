# SpecProof Architecture

SpecProof is a callable, trust-first procurement specialist suite designed to integrate seamlessly with **Amber** (Kaya AI's procurement coordinator) over **MCP (`stdio` / `streamable-http`)** or the CLI.

## System Data Flow

```mermaid
flowchart TD
    Amber["Kaya Amber / CLI / Client"] -->|"MCP: check_spec_compliance / level_bids"| MCP["SpecProof MCP Server (mcp_server.py)"]
    MCP --> Ingest["Ingest & CSI Spec Parser\n(PyMuPDF, pdfplumber, python-docx)"]
    Ingest --> Decomp["Atomic Condition Decomposition\n(shall vs should/may, span check)"]
    Ingest --> Chunker["Page-Aware & Table-Aware Chunker"]
    Chunker --> Ret["Hybrid Retriever\n(BM25 + bge-small-en-v1.5 + RRF)"]
    Decomp --> Num["Deterministic Numeric Engine\n(regex + pint unit conversions)"]
    Ret --> Num
    Ret --> Judge["Compliance Judge\n(Failover LLM, temp=0, JSON schema)"]
    Num --> Judge
    Judge --> Verifier["Deterministic Trust Verifier\n(Quote fuzzy>=0.92 + exact numeric tokens\n+ Entailment + Placeholder/OCR check)"]
    Verifier --> Cal["Calibrated Confidence & Abstention\n(risk-coverage threshold -> needs_human_review)"]
    Cal --> CompOut["ComplianceReport (JSON + MD)"]
    CompOut --> Leveling["Bid Leveling Specialist\n(Commercial + Scope Matrix + Schedule Float + Risk)"]
    Leveling --> LvlOut["LevelingReport (JSON + MD + CSV)"]
    Judge -.-> Trace["JSONL Telemetry Trace (runs/trace_*.jsonl)"]
```

## Shared Schema & Trust Guarantees
1. **No evidence, no claim:** Every `complies` or `deviates` status requires at least one code-verified `Citation` (`verified=True`).
2. **Numeric-token exactness:** Quote verification requires fuzzy match >= 0.92 **and** exact matching of every numeric token (`2000` cannot match `4000`).
3. **Deterministic math:** All unit conversions (`kA` vs `A`, `kV` vs `V`, `weeks` vs `days`), schedule `float_days`, and allowance-adjusted prices are computed in Python (`pint`, `python-dateutil`).
4. **Silence != Agreement:** Bid scope leveling explicitly distinguishes `included`, `excluded`, `qualified`, and `not_stated`.

