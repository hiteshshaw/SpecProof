"""Full live FastAPI web app for SpecProof (landing overview, benchmarks, and live runs)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
import uvicorn

from specproof import __version__
from specproof.config import get_settings
from specproof.llm.providers import get_active_providers, provider_health_report
from specproof.mcp_jobs import (
    read_job_result,
    read_job_status,
    start_compliance_job,
    start_leveling_job,
)
from specproof.schemas import SCHEMA_VERSION, ComplianceOptions, ProjectContext

HTML_PATH = Path(__file__).with_name("web_demo.html")
RESULTS_DIR = REPO_ROOT / "eval" / "results"
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"
ALLOWED_CHARTS = {
    "test_real_accuracy_bar.png",
    "test_real_risk_coverage.png",
    "test_real_confusion_matrix.png",
}
ALLOWED_SAMPLES = {
    "demo_spec_mv_switchgear.pdf",
    "bid_northwind_synthetic.pdf",
    "bid_arcguard_synthetic.pdf",
    "bid_meridian_synthetic.pdf",
    "test_spec_padmount_switchgear.pdf",
    "test_bid_cascade_synthetic.pdf",
    "stress_guide_spec_notes.pdf",
    "stress_scanned_page.pdf",
    "stress_irrelevant_hvac.pdf",
}

app = FastAPI(title="SpecProof — Verifiable Spec & Bid Leveling", version=__version__)


def _encode_upload(upload: UploadFile) -> tuple[str, str]:
    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{upload.filename}' is empty.")
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, upload.filename or "document.pdf"


def _validate_provider(pin_provider: Optional[str]) -> Optional[str]:
    clean = (pin_provider or "").strip().lower() or None
    if clean == "mock":
        return "mock"
    settings = get_settings()
    if clean:
        active = get_active_providers([clean])
        if not active:
            raise HTTPException(
                status_code=400,
                detail=f"Provider '{clean}' has no API key configured in .env. Switch to Auto, another configured key, or Mock.",
            )
        return clean
    if not get_active_providers(settings.llm_providers):
        raise HTTPException(
            status_code=400,
            detail="No LLM API key configured in .env. Add a key (e.g. NVIDIA_API_KEY) or choose Mock mode for offline preview.",
        )
    return None


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the full SpecProof live website."""
    return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return configured provider readiness (without secrets) and sample fixture status."""
    settings = get_settings()
    synth_dir = REPO_ROOT / "data" / "synthetic"
    sample_ready = (
        (synth_dir / "demo_spec_mv_switchgear.pdf").exists()
        and (synth_dir / "bid_northwind_synthetic.pdf").exists()
        and (synth_dir / "bid_arcguard_synthetic.pdf").exists()
        and (synth_dir / "bid_meridian_synthetic.pdf").exists()
    )
    return {
        "status": "ok",
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "abstain_threshold": settings.abstain_threshold,
        "embed_model": settings.embed_model,
        "sample_ready": sample_ready,
        "providers": provider_health_report(settings.llm_providers),
    }


@app.get("/api/benchmarks")
def benchmarks() -> dict[str, Any]:
    """Return saved held-out test_real evaluation metrics and chart endpoints."""
    metrics_path = RESULTS_DIR / "test_real_metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Saved test_real_metrics.json not found.")
    raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    comp = raw.get("compliance", {})
    systems = []
    for name in ["Majority-Class", "Plain-LLM", "Naive-RAG", "SpecProof"]:
        if name in comp:
            entry = dict(comp[name])
            entry["name"] = name
            entry.pop("risk_coverage_curve", None)
            systems.append(entry)
    return {
        "split": raw.get("split", "test_real"),
        "systems": systems,
        "operational": raw.get("operational", {}),
        "charts": [
            {"id": "accuracy", "title": "Exact Correct vs. Acceptable Abstain vs. Unsafe Wrong", "url": "/api/charts/test_real_accuracy_bar.png"},
            {"id": "risk", "title": "Risk-Coverage Trade-Off Curve", "url": "/api/charts/test_real_risk_coverage.png"},
            {"id": "confusion", "title": "SpecProof Confusion Matrix (N = 41)", "url": "/api/charts/test_real_confusion_matrix.png"},
        ],
    }


@app.get("/api/charts/{chart_name}")
def get_chart(chart_name: str) -> FileResponse:
    """Serve allowlisted saved evaluation PNG charts."""
    if chart_name not in ALLOWED_CHARTS:
        raise HTTPException(status_code=404, detail="Chart not found.")
    path = RESULTS_DIR / chart_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart file missing on disk.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/samples/{sample_name}")
def get_sample_pdf(sample_name: str) -> FileResponse:
    """Serve allowlisted built-in synthetic sample PDFs for preview/download."""
    if sample_name not in ALLOWED_SAMPLES:
        raise HTTPException(status_code=404, detail="Sample file not found.")
    path = SYNTH_DIR / sample_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing on disk.")
    return FileResponse(path, media_type="application/pdf", filename=sample_name)


@app.post("/api/compliance")
def create_compliance_job(
    use_sample: bool = Form(False),
    sample_spec: str = Form("demo_spec_mv_switchgear.pdf"),
    sample_supplier: str = Form("bid_northwind_synthetic.pdf"),
    max_requirements: int = Form(3),
    fast_mode: bool = Form(True),
    pin_provider: Optional[str] = Form(None),
    spec_file: Optional[UploadFile] = File(None),
    supplier_file: Optional[UploadFile] = File(None),
) -> dict[str, Any]:
    """Start a background compliance check on uploaded PDFs or built-in sample PDFs."""
    pinned = _validate_provider(pin_provider)
    opts = ComplianceOptions(
        max_requirements=max(1, min(int(max_requirements), 60)),
        concurrency=3 if fast_mode else 2,
        enable_entailment_verifier=not fast_mode,
        enable_self_consistency=not fast_mode,
    )

    if use_sample:
        if sample_spec not in ALLOWED_SAMPLES or sample_supplier not in ALLOWED_SAMPLES:
            raise HTTPException(status_code=400, detail="Unknown sample PDF selection.")
        spec_path = SYNTH_DIR / sample_spec
        supplier_path = SYNTH_DIR / sample_supplier
        if not spec_path.exists() or not supplier_path.exists():
            raise HTTPException(status_code=404, detail="Sample synthetic PDFs not found.")
        return start_compliance_job(
            spec_path=str(spec_path),
            supplier_path=str(supplier_path),
            options=opts,
            pin_provider=pinned,
        )

    if not spec_file or not supplier_file:
        raise HTTPException(
            status_code=400,
            detail="Please upload both a specification file and a supplier bid file (or select Built-in Sample).",
        )
    spec_b64, spec_name = _encode_upload(spec_file)
    sup_b64, sup_name = _encode_upload(supplier_file)
    return start_compliance_job(
        options=opts,
        spec_b64=spec_b64,
        spec_filename=spec_name,
        supplier_b64=sup_b64,
        supplier_filename=sup_name,
        pin_provider=pinned,
    )


@app.post("/api/leveling")
def create_leveling_job(
    use_sample: bool = Form(False),
    need_by_date: str = Form("2027-07-01"),
    assumed_award_date: str = Form("2027-01-15"),
    approval_duration_days: int = Form(30),
    allowances_json: str = Form(
        '{"commissioning_startup": 25000, "delivery_freight": 8000, "offloading_setting": 6000}'
    ),
    max_requirements: int = Form(3),
    fast_mode: bool = Form(True),
    pin_provider: Optional[str] = Form(None),
    spec_file: Optional[UploadFile] = File(None),
    bid_files: Optional[list[UploadFile]] = File(None),
) -> dict[str, Any]:
    """Start a background multi-bid leveling job on uploaded PDFs or built-in sample PDFs."""
    pinned = _validate_provider(pin_provider)
    try:
        raw_allowances = json.loads(allowances_json or "{}")
        allowances = {str(k): float(v) for k, v in raw_allowances.items()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid allowances JSON: {exc}") from exc

    ctx = ProjectContext(
        need_by_date=need_by_date,
        assumed_award_date=assumed_award_date or None,
        approval_duration_days=int(approval_duration_days),
        allowances=allowances,
    )
    opts = ComplianceOptions(
        max_requirements=max(1, min(int(max_requirements), 60)),
        concurrency=3 if fast_mode else 2,
        enable_entailment_verifier=not fast_mode,
        enable_self_consistency=not fast_mode,
    )

    if use_sample:
        synth = REPO_ROOT / "data" / "synthetic"
        spec_path = synth / "demo_spec_mv_switchgear.pdf"
        bid_paths = [
            synth / "bid_northwind_synthetic.pdf",
            synth / "bid_arcguard_synthetic.pdf",
            synth / "bid_meridian_synthetic.pdf",
        ]
        if not spec_path.exists() or any(not b.exists() for b in bid_paths):
            raise HTTPException(status_code=404, detail="Sample synthetic PDFs not found.")
        return start_leveling_job(
            project_context=ctx,
            spec_path=str(spec_path),
            bid_paths=[str(b) for b in bid_paths],
            compliance_options=opts,
            pin_provider=pinned,
        )

    if not spec_file or not bid_files:
        raise HTTPException(
            status_code=400,
            detail="Please upload a specification file and at least one bid PDF (or select Built-in Sample).",
        )
    spec_b64, spec_name = _encode_upload(spec_file)
    bids_payload = []
    for bf in bid_files:
        b64, fname = _encode_upload(bf)
        bids_payload.append({"file_b64": b64, "filename": fname})
    return start_leveling_job(
        project_context=ctx,
        spec_b64=spec_b64,
        spec_filename=spec_name,
        bids_b64=bids_payload,
        compliance_options=opts,
        pin_provider=pinned,
    )


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    """Poll background job status."""
    try:
        return read_job_status(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str) -> dict[str, Any]:
    """Fetch completed job report JSON."""
    try:
        return read_job_result(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpecProof live web application")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
