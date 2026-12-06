"""Typer CLI for SpecProof: requirements, comply, level, eval, mcp, and demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from specproof.compliance.pipeline import run_compliance
from specproof.compliance.requirements import extract_requirements
from specproof.config import REPO_ROOT, get_settings
from specproof.ingest.loaders import load_document
from specproof.leveling.pipeline import run_leveling
from specproof.leveling.report import write_compliance_outputs, write_leveling_outputs
from specproof.llm.client import LLMClient
from specproof.llm.providers import get_active_providers
from specproof.mcp_server import main as run_mcp_main
from specproof.schemas import ComplianceOptions, ProjectContext, RequirementsList
from specproof.telemetry import RunTracer, utc_now_iso

app = typer.Typer(
    name="specproof",
    help="Verifiable Spec & Submittal Compliance and Bid Leveling specialist agents.",
    no_args_is_help=True,
)
console = Console()


def _ensure_provider_configured() -> None:
    settings = get_settings()
    active = get_active_providers(settings.llm_providers)
    if not active:
        console.print(
            "[bold red]No LLM API key configured.[/bold red]\n"
            "Copy `.env.example` to `.env` (or export one key in your shell) with any free-tier key:\n"
            "  - NVIDIA_API_KEY\n"
            "  - GEMINI_API_KEY\n"
            "  - GROQ_API_KEY\n"
            "  - OPENROUTER_API_KEY\n"
            "Windows PowerShell example: `$env:NVIDIA_API_KEY = \"your_key_here\"`.\n"
            "Or run local Ollama (`LLM_PROVIDERS=local`), offline unit tests (`python -m pytest`), "
            "or deterministic mock smoke (`LLM_PROVIDERS=mock python -m specproof.cli demo --quick`)."
        )
        raise typer.Exit(code=2)


@app.command()
def requirements(
    spec_path: Path = typer.Argument(..., exists=True, help="Specification PDF, DOCX, or TXT."),
    max_requirements: int = typer.Option(60, help="Maximum spec paragraphs to decompose."),
    out: Optional[Path] = typer.Option(None, "--out", help="Optional JSON output path."),
) -> None:
    """Parse a specification and decompose requirements into atomic conditions."""
    _ensure_provider_configured()
    tracer = RunTracer()
    llm = LLMClient(tracer=tracer)
    doc = load_document(spec_path)
    reqs, skipped_paras, warnings = extract_requirements(doc, llm, max_requirements=max_requirements, tracer=tracer)
    res = RequirementsList(
        run_id=tracer.run_id,
        generated_at=utc_now_iso(),
        spec_doc_id=doc.doc_id,
        spec_doc_name=doc.doc_name,
        requirements=reqs,
        skipped_count=len(skipped_paras),
        skipped_paragraphs=skipped_paras,
        merged_duplicates_count=sum(len(c.duplicates) for r in reqs for c in r.conditions),
        model_info=tracer.model_info_summary(),
        cost_latency=tracer.cost_latency_summary(),
        warnings=warnings,
        trace_path=str(tracer.trace_path),
    )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(res.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Wrote {len(reqs)} requirements to {out}[/green]")
    else:
        console.print_json(res.model_dump_json())


@app.command()
def comply(
    spec_path: Path = typer.Argument(..., exists=True, help="Specification PDF, DOCX, or TXT."),
    supplier_path: Path = typer.Argument(..., exists=True, help="Supplier submittal/datasheet/bid."),
    out: Path = typer.Option(Path("out/comply"), "--out", help="Output directory."),
    max_requirements: int = typer.Option(60, help="Max requirements to evaluate."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Process only the first N requirements."),
    abstain_threshold: Optional[float] = typer.Option(None, help="Override abstention threshold."),
    no_dense: bool = typer.Option(False, "--no-dense", help="Use BM25 retrieval only (skip dense embeddings)."),
    pin_provider: Optional[str] = typer.Option(None, "--pin-provider", help="Pin run to one provider and disable failover."),
    concurrency: int = typer.Option(1, "--concurrency", min=1, help="Max concurrent LLM calls (default 1)."),
) -> None:
    """Check supplier document compliance against a specification."""
    _ensure_provider_configured()
    eff_limit = limit if limit is not None else max_requirements
    opts = ComplianceOptions(
        max_requirements=eff_limit,
        abstain_threshold=abstain_threshold,
        use_dense=False if no_dense else None,
        concurrency=concurrency,
    )
    tracer = RunTracer()
    pinned_llm = (
        LLMClient(
            tracer=tracer,
            pin_provider=pin_provider,
            allow_failover=not bool(pin_provider),
            max_concurrency=concurrency,
        )
        if (pin_provider or concurrency != 1)
        else None
    )
    try:
        report = run_compliance(spec_path, supplier_path, options=opts, llm=pinned_llm, tracer=tracer)
    except Exception as exc:
        tracer.log_step("comply:fatal", error=f"{type(exc).__name__}: {exc}", status="error")
        sys.stderr.write(f"[specproof:{tracer.run_id}] FATAL: {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        raise
    paths = write_compliance_outputs(report, out)

    counts = report.summary.get("condition_status_counts", {})
    table = Table(title=f"SpecProof Compliance Summary (run {report.run_id})")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Requirements", str(report.summary.get("total_requirements", 0)))
    table.add_row("Conditions", str(report.summary.get("total_conditions", 0)))
    table.add_row("Complies / Deviates / Missing / Review", f"{counts.get('complies',0)} / {counts.get('deviates',0)} / {counts.get('missing',0)} / {counts.get('needs_human_review',0)}")
    table.add_row("Verified Citation Rate", f"{report.summary.get('verified_citation_rate', 1.0):.1%}")
    table.add_row("Wall Time / Calls", f"{report.cost_latency.get('wall_seconds')}s / {report.cost_latency.get('llm_calls')} calls")
    per_prov = report.cost_latency.get("per_provider", {})
    if per_prov:
        prov_str = ", ".join(
            f"{p}: {v.get('calls',0)} ok / {v.get('failures',0)} fail ({v.get('seconds',0)}s, {v.get('total_tokens',0)} tok)"
            for p, v in per_prov.items()
        )
        table.add_row("Per-Provider", prov_str)
    console.print(table)
    console.print(f"Reports saved: {paths['json']} and {paths['markdown']}")
    console.print(f"Trace saved: {report.trace_path}")


@app.command()
def level(
    spec_path: Path = typer.Argument(..., exists=True, help="Specification document."),
    bid_paths: list[Path] = typer.Argument(..., help="Two or more supplier bid documents."),
    need_by: str = typer.Option(..., "--need-by", help="Project need-by date (YYYY-MM-DD)."),
    assumed_award: Optional[str] = typer.Option(None, "--assumed-award", help="Assumed award date (YYYY-MM-DD)."),
    approval_days: Optional[int] = typer.Option(None, "--approval-days", help="Submittal approval duration in days."),
    allowance: list[str] = typer.Option(
        [],
        "--allowance",
        help="Caller-provided scope allowance as item=amount (repeatable, e.g. delivery_freight=8000).",
    ),
    out: Path = typer.Option(Path("out/level"), "--out", help="Output directory."),
    max_requirements: int = typer.Option(60, help="Max spec requirements to evaluate."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Process only the first N requirements."),
    no_dense: bool = typer.Option(False, "--no-dense", help="Use BM25 retrieval only (skip dense embeddings)."),
    pin_provider: Optional[str] = typer.Option(None, "--pin-provider", help="Pin run to one provider and disable failover."),
    concurrency: int = typer.Option(1, "--concurrency", min=1, help="Max concurrent LLM calls (default 1)."),
) -> None:
    """Level multiple supplier bids on compliance, scope, schedule, and commercial risk."""
    _ensure_provider_configured()
    parsed_allowances: dict[str, float] = {}
    for entry in allowance:
        if "=" not in entry:
            raise typer.BadParameter(f"Invalid --allowance '{entry}'; expected format item=amount.")
        item_k, amt_s = entry.split("=", 1)
        item_clean = item_k.strip()
        if not item_clean:
            raise typer.BadParameter(f"Invalid --allowance '{entry}'; item name cannot be empty.")
        try:
            parsed_allowances[item_clean] = float(amt_s.strip().replace(",", "").replace("$", ""))
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid --allowance amount in '{entry}': {exc}") from exc

    ctx = ProjectContext(
        need_by_date=need_by,
        assumed_award_date=assumed_award,
        approval_duration_days=approval_days,
        allowances=parsed_allowances,
    )
    eff_limit = limit if limit is not None else max_requirements
    opts = ComplianceOptions(
        max_requirements=eff_limit,
        use_dense=False if no_dense else None,
        concurrency=concurrency,
    )
    tracer = RunTracer()
    pinned_llm = (
        LLMClient(
            tracer=tracer,
            pin_provider=pin_provider,
            allow_failover=not bool(pin_provider),
            max_concurrency=concurrency,
        )
        if (pin_provider or concurrency != 1)
        else None
    )
    try:
        report = run_leveling(
            spec_path,
            bid_paths,
            project_context=ctx,
            compliance_options=opts,
            llm=pinned_llm,
            tracer=tracer,
        )
    except Exception as exc:
        tracer.log_step("level:fatal", error=f"{type(exc).__name__}: {exc}", status="error")
        sys.stderr.write(f"[specproof:{tracer.run_id}] FATAL: {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        raise
    paths = write_leveling_outputs(report, out)

    console.print(f"[bold]Decision:[/bold] {report.recommendation.decision} (conf={report.recommendation.confidence:.2f})")
    if report.recommendation.policy_rule_fired:
        console.print(f"[bold]Policy Rule:[/bold] {report.recommendation.policy_rule_fired}")
    for r in report.recommendation.reasons:
        console.print(f"  - {r}")
    console.print(f"Reports saved: {paths['json']}, {paths['markdown']}, {paths['csv']}")


@app.command("eval")
def run_eval_cmd(
    split: str = typer.Option("test", "--split", help="Dataset split: dev, test, or stress."),
    out_dir: Path = typer.Option(REPO_ROOT / "eval" / "results", "--out", help="Results directory."),
    baselines: bool = typer.Option(True, "--baselines/--no-baselines", help="Include plain-LLM and naive-RAG baselines."),
    mock: bool = typer.Option(False, "--mock", help="Run using deterministic mock LLM for offline smoke check."),
    pin_provider: Optional[str] = typer.Option(None, "--pin-provider", help="Pin evaluation to one provider and disable failover."),
) -> None:
    """Run evaluation suite on dev/test/stress cases and generate metrics & charts."""
    if not mock:
        _ensure_provider_configured()
    from eval.run_eval import execute_eval

    execute_eval(
        split=split,
        out_dir=out_dir,
        include_baselines=baselines,
        use_mock=mock,
        pin_provider=pin_provider,
    )


@app.command()
def mcp(
    transport: str = typer.Option("stdio", "--transport", help="stdio or http"),
) -> None:
    """Launch the SpecProof MCP server."""
    run_mcp_main(["--transport", transport])


@app.command()
def demo(
    out: Path = typer.Option(Path("out/demo"), "--out", help="Demo output directory."),
    need_by: str = typer.Option("2027-07-01", "--need-by", help="Demo need-by date."),
    quick: bool = typer.Option(
        True,
        "--quick/--full",
        help="Quick smoke demo (default: Bid 1 compliance with --limit 5, ~2 min) vs full demo (compliance + 3-bid leveling, ~12 min).",
    ),
) -> None:
    """Run quick smoke (--quick, default) or full compliance + 3-bid leveling (--full) demo."""
    _ensure_provider_configured()
    spec = REPO_ROOT / "data" / "synthetic" / "demo_spec_mv_switchgear.pdf"
    bids = [
        REPO_ROOT / "data" / "synthetic" / "bid_northwind_synthetic.pdf",
        REPO_ROOT / "data" / "synthetic" / "bid_meridian_synthetic.pdf",
        REPO_ROOT / "data" / "synthetic" / "bid_arcguard_synthetic.pdf",
    ]
    if not spec.exists() or any(not b.exists() for b in bids):
        console.print("[yellow]Demo fixtures missing; generating synthetic fixtures first...[/yellow]")
        from data.synthetic.generate_fixtures import generate_all

        generate_all()

    if quick:
        console.print(
            "[bold cyan]SpecProof Quick Smoke Demo[/bold cyan] "
            "(single bid compliance on Bid 1 with `--limit 5`; leveling report skipped for ~2 min runtime)."
        )
        comp = run_compliance(spec, bids[0], options=ComplianceOptions(max_requirements=5))
        comp_paths = write_compliance_outputs(comp, out / "compliance_bid1_quick")
        counts = comp.summary.get("condition_status_counts", {})
        console.print(
            f"[bold green]Quick smoke demo complete![/bold green] "
            f"Reqs={comp.summary.get('total_requirements', 0)}, "
            f"Conds={comp.summary.get('total_conditions', 0)} "
            f"(complies={counts.get('complies', 0)}, deviates={counts.get('deviates', 0)}, "
            f"missing={counts.get('missing', 0)}, review={counts.get('needs_human_review', 0)}), "
            f"calls={comp.cost_latency.get('llm_calls', 0)}, "
            f"wall={comp.cost_latency.get('wall_seconds', 0)}s"
        )
        console.print(f"Compliance markdown: {comp_paths['markdown']}")
        console.print(f"Compliance JSON: {comp_paths['json']}")
        console.print(
            "[dim]Note: This is a smoke demo (the 3-bid leveling report was NOT run). "
            "Run `python -m specproof.cli demo --full` (or `make demo-full`) for full compliance + 3-bid leveling (~12 min).[/dim]"
        )
        return

    console.print("[bold cyan]1/2 Running Spec & Submittal Compliance on Bid 1 (~3 min)...[/bold cyan]")
    comp = run_compliance(spec, bids[0], options=ComplianceOptions(max_requirements=25))
    comp_paths = write_compliance_outputs(comp, out / "compliance_bid1")
    console.print(f"Compliance markdown: {comp_paths['markdown']}")

    console.print("[bold cyan]2/2 Running 3-Bid Leveling Suite (~9 min)...[/bold cyan]")
    ctx = ProjectContext(
        need_by_date=need_by,
        assumed_award_date="2027-01-15",
        allowances={"commissioning_startup": 28000.0},
    )
    lvl = run_leveling(spec, bids, project_context=ctx, compliance_options=ComplianceOptions(max_requirements=25))
    lvl_paths = write_leveling_outputs(lvl, out / "leveling")
    console.print(f"[bold green]Full demo complete![/bold green] Decision: {lvl.recommendation.decision}")
    console.print(f"Leveling report: {lvl_paths['markdown']}")
    console.print(f"Scope CSV: {lvl_paths['csv']}")


if __name__ == "__main__":
    app()

