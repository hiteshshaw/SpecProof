"""MCP Server exposing SpecProof specialist agents (stdio and streamable-http)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Optional

import anyio

try:
    from mcp.server.mcpserver import Context, MCPServer
except ImportError:  # pragma: no cover - mcp < 2.0 fallback
    from mcp.server.fastmcp import Context, FastMCP as MCPServer  # type: ignore

from specproof import __version__
from specproof.config import get_settings
from specproof.llm.providers import provider_health_report
from specproof.mcp_jobs import (
    materialize_mcp_input,
    read_job_result,
    read_job_status,
    start_compliance_job,
    start_leveling_job,
)
from specproof.schemas import (
    SCHEMA_VERSION,
    ComplianceOptions,
    ComplianceReport,
    LevelingReport,
    ProjectContext,
    RequirementsList,
)
from specproof.telemetry import RunTracer, utc_now_iso

_materialize_input = materialize_mcp_input


mcp = MCPServer("SpecProof")


@mcp.tool()
async def health() -> dict[str, Any]:
    """Return provider readiness, configured models, SpecProof version, and schema version."""
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "abstain_threshold": settings.abstain_threshold,
        "max_requirements": settings.max_requirements,
        "embed_model": settings.embed_model,
        "providers": provider_health_report(settings.llm_providers),
    }


@mcp.tool()
async def list_requirements(
    spec_path: Optional[str] = None,
    max_requirements: int = 60,
    file_b64: Optional[str] = None,
    filename: Optional[str] = None,
) -> RequirementsList:
    """Parse a specification PDF/DOCX/TXT and decompose it into atomic checkable conditions."""
    from specproof.compliance.requirements import extract_requirements
    from specproof.ingest.loaders import load_document
    from specproof.llm.client import LLMClient

    tracer = RunTracer()
    llm = LLMClient(tracer=tracer)
    with tempfile.TemporaryDirectory() as tmp:
        p = _materialize_input(Path(tmp), spec_path, file_b64, filename, "spec")
        doc = load_document(p)
        reqs, skipped_paras, warnings = extract_requirements(
            doc, llm, max_requirements=max_requirements, tracer=tracer
        )
    return RequirementsList(
        run_id=tracer.run_id,
        generated_at=utc_now_iso(),
        spec_doc_id=doc.doc_id,
        spec_doc_name=doc.doc_name,
        requirements=reqs,
        skipped_count=len(skipped_paras),
        skipped_paragraphs=skipped_paras,
        model_info=tracer.model_info_summary(),
        cost_latency=tracer.cost_latency_summary(),
        warnings=warnings,
        trace_path=str(tracer.trace_path),
    )


@mcp.tool()
async def check_spec_compliance(
    spec_path: Optional[str] = None,
    supplier_path: Optional[str] = None,
    options: Optional[ComplianceOptions] = None,
    spec_b64: Optional[str] = None,
    spec_filename: Optional[str] = None,
    supplier_b64: Optional[str] = None,
    supplier_filename: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> ComplianceReport:
    """Synchronous compliance check intended ONLY for small `--limit` / smoke runs (<60s). For full specs use `start_compliance`."""
    from specproof.compliance.pipeline import run_compliance

    if ctx:
        await ctx.report_progress(0, 100, "Starting spec compliance check")

    def _run() -> ComplianceReport:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s_path = _materialize_input(tmp_dir, spec_path, spec_b64, spec_filename, "spec")
            sup_path = _materialize_input(
                tmp_dir, supplier_path, supplier_b64, supplier_filename, "supplier"
            )
            return run_compliance(
                spec_path=s_path,
                supplier_path=sup_path,
                options=options,
            )

    report = await anyio.to_thread.run_sync(_run)

    if ctx:
        await ctx.report_progress(100, 100, "Compliance check complete")
    return report


@mcp.tool()
async def level_bids(
    project_context: ProjectContext,
    spec_path: Optional[str] = None,
    bid_paths: Optional[list[str]] = None,
    spec_b64: Optional[str] = None,
    spec_filename: Optional[str] = None,
    bids_b64: Optional[list[dict[str, str]]] = None,
    compliance_options: Optional[ComplianceOptions] = None,
    ctx: Optional[Context] = None,
) -> LevelingReport:
    """Synchronous bid leveling intended ONLY for small `--limit` / smoke runs (<60s). For full runs use `start_leveling`."""
    from specproof.leveling.pipeline import run_leveling

    if ctx:
        await ctx.report_progress(0, 100, "Starting multi-bid leveling")

    def _run() -> LevelingReport:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s_path = _materialize_input(tmp_dir, spec_path, spec_b64, spec_filename, "spec")
            resolved_bids: list[Path] = []
            if bid_paths:
                for idx, bp in enumerate(bid_paths):
                    resolved_bids.append(_materialize_input(tmp_dir, bp, None, None, f"bid_{idx+1}"))
            elif bids_b64:
                for idx, item in enumerate(bids_b64):
                    resolved_bids.append(
                        _materialize_input(
                            tmp_dir,
                            None,
                            item.get("file_b64"),
                            item.get("filename") or f"bid_{idx+1}.pdf",
                            f"bid_{idx+1}",
                        )
                    )
            else:
                raise ValueError("Must provide bid_paths or bids_b64.")

            return run_leveling(
                spec_path=s_path,
                bid_paths=resolved_bids,
                project_context=project_context,
                compliance_options=compliance_options,
            )

    report = await anyio.to_thread.run_sync(_run)

    if ctx:
        await ctx.report_progress(100, 100, "Bid leveling complete")
    return report


@mcp.tool()
async def start_leveling(
    project_context: ProjectContext,
    spec_path: Optional[str] = None,
    bid_paths: Optional[list[str]] = None,
    spec_b64: Optional[str] = None,
    spec_filename: Optional[str] = None,
    bids_b64: Optional[list[dict[str, str]]] = None,
    compliance_options: Optional[ComplianceOptions] = None,
    pin_provider: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict[str, Any]:
    """Start multi-bid leveling asynchronously in a background job; returns job_id immediately."""
    meta = start_leveling_job(
        project_context=project_context,
        spec_path=spec_path,
        bid_paths=bid_paths,
        spec_b64=spec_b64,
        spec_filename=spec_filename,
        bids_b64=bids_b64,
        compliance_options=compliance_options,
        pin_provider=pin_provider,
    )
    if ctx:
        await ctx.report_progress(0, 100, f"Queued leveling job {meta['job_id']}")
    return meta


@mcp.tool()
async def start_compliance(
    spec_path: Optional[str] = None,
    supplier_path: Optional[str] = None,
    options: Optional[ComplianceOptions] = None,
    spec_b64: Optional[str] = None,
    spec_filename: Optional[str] = None,
    supplier_b64: Optional[str] = None,
    supplier_filename: Optional[str] = None,
    pin_provider: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict[str, Any]:
    """Start compliance check asynchronously in a background job (>60s safe); returns job_id immediately."""
    meta = start_compliance_job(
        spec_path=spec_path,
        supplier_path=supplier_path,
        options=options,
        spec_b64=spec_b64,
        spec_filename=spec_filename,
        supplier_b64=supplier_b64,
        supplier_filename=supplier_filename,
        pin_provider=pin_provider,
    )
    if ctx:
        await ctx.report_progress(0, 100, f"Queued compliance job {meta['job_id']}")
    return meta


@mcp.tool()
async def get_job_status(job_id: str, ctx: Optional[Context] = None) -> dict[str, Any]:
    """Return live job stage, percent, elapsed seconds, and provider calls so far."""
    st = read_job_status(job_id)
    if ctx:
        await ctx.report_progress(int(st.get("percent", 0)), 100, str(st.get("stage", "")))
    return st


@mcp.tool()
async def get_job_result(job_id: str) -> dict[str, Any]:
    """Fetch the persisted result JSON for a completed background MCP job."""
    return read_job_result(job_id)


@mcp.tool()
async def explain_finding(report_path: str, id: str) -> dict[str, Any]:
    """Return the detailed record and JSONL execution trace for a requirement, condition, or bid."""
    rp = Path(report_path)
    if not rp.exists():
        raise FileNotFoundError(f"Report not found: {report_path}")
    data = json.loads(rp.read_text(encoding="utf-8"))

    matches: list[dict[str, Any]] = []
    for req in data.get("requirements", []):
        if req.get("requirement_id") == id:
            matches.append({"type": "requirement", "record": req})
        for cond in req.get("conditions", []):
            if cond.get("condition_id") == id:
                matches.append({"type": "condition", "record": cond})

    for rf in data.get("risk_flags", []):
        if rf.get("bid_id") == id:
            matches.append({"type": "risk_flag", "record": rf})

    trace_events: list[dict[str, Any]] = []
    trace_path = data.get("trace_path")
    if trace_path and Path(trace_path).exists():
        for line in Path(trace_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if id in line or len(trace_events) < 20:
                trace_events.append(ev)

    return {
        "schema_version": SCHEMA_VERSION,
        "report_path": str(rp),
        "query_id": id,
        "matches": matches,
        "trace_path": trace_path,
        "trace_events_sample": trace_events[:25],
    }


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entrypoint to run the SpecProof MCP server."""
    parser = argparse.ArgumentParser(description="SpecProof MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="MCP transport mode (stdio or streamable-http).",
    )
    args = parser.parse_args(argv)
    transport = "streamable-http" if args.transport == "http" else "stdio"
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
