"""Background job manager for long-running MCP compliance and leveling runs."""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from specproof.config import get_settings
from specproof.schemas import SCHEMA_VERSION, ComplianceOptions, ProjectContext
from specproof.telemetry import RunTracer, utc_now_iso

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_B64_BYTES = 25 * 1024 * 1024

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


def materialize_mcp_input(
    dest_dir: Path,
    file_path: Optional[str],
    file_b64: Optional[str],
    filename: Optional[str],
    label: str,
) -> Path:
    """Resolve either a local path or safely decoded base64 payload into a validated Path."""
    if file_path:
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"{label} file not found: {file_path}")
        if p.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported {label} extension '{p.suffix}'.")
        return p

    if file_b64:
        raw = base64.b64decode(file_b64, validate=True)
        if len(raw) > MAX_B64_BYTES:
            raise ValueError(f"{label} payload exceeds {MAX_B64_BYTES} byte limit.")
        safe_name = Path(filename or f"{label}.pdf").name
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported {label} extension '{ext}'.")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / safe_name
        dest.write_bytes(raw)
        return dest

    raise ValueError(f"Must provide either {label}_path or {label}_b64.")


def _jobs_root() -> Path:
    root = get_settings().trace_dir / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _write_status(job_dir: Path, payload: dict[str, Any]) -> None:
    status_path = job_dir / "status.json"
    tmp_path = job_dir / "status.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(status_path)


def _live_provider_calls(tracer: RunTracer) -> dict[str, Any]:
    return {
        "total": tracer.llm_calls,
        "per_provider": dict(tracer.providers_used),
        "tokens_in": tracer.tokens_in,
        "tokens_out": tracer.tokens_out,
    }


def start_leveling_job(
    project_context: ProjectContext,
    spec_path: Optional[str] = None,
    bid_paths: Optional[list[str]] = None,
    spec_b64: Optional[str] = None,
    spec_filename: Optional[str] = None,
    bids_b64: Optional[list[dict[str, str]]] = None,
    compliance_options: Optional[ComplianceOptions] = None,
    pin_provider: Optional[str] = None,
) -> dict[str, Any]:
    """Persist inputs and spawn a background thread for `run_leveling`, returning job metadata immediately."""
    from specproof.leveling.pipeline import run_leveling
    from specproof.llm.client import LLMClient

    job_id = uuid.uuid4().hex[:12]
    job_dir = _jobs_root() / job_id
    inputs_dir = job_dir / "inputs"
    job_dir.mkdir(parents=True, exist_ok=True)

    s_path = materialize_mcp_input(inputs_dir, spec_path, spec_b64, spec_filename, "spec")
    resolved_bids: list[Path] = []
    if bid_paths:
        for idx, bp in enumerate(bid_paths):
            resolved_bids.append(materialize_mcp_input(inputs_dir, bp, None, None, f"bid_{idx + 1}"))
    elif bids_b64:
        for idx, item in enumerate(bids_b64):
            resolved_bids.append(
                materialize_mcp_input(
                    inputs_dir,
                    None,
                    item.get("file_b64"),
                    item.get("filename") or f"bid_{idx + 1}.pdf",
                    f"bid_{idx + 1}",
                )
            )
    else:
        raise ValueError("Must provide bid_paths or bids_b64.")

    tracer = RunTracer(run_id=job_id, stream_stderr=False)
    llm = (
        LLMClient(tracer=tracer, pin_provider=pin_provider, allow_failover=False)
        if pin_provider
        else LLMClient(tracer=tracer)
    )
    started_perf = time.perf_counter()
    result_path = job_dir / "result.json"

    init_status: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "job_type": "leveling",
        "status": "queued",
        "stage": "Queued",
        "percent": 0,
        "started_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "elapsed_seconds": 0.0,
        "provider_calls": _live_provider_calls(tracer),
        "error": None,
        "result_path": str(result_path),
    }
    _write_status(job_dir, init_status)

    def _on_progress(step_idx: int, total_steps: int, msg: str) -> None:
        pct = int(min(98, max(5, round((step_idx / max(total_steps, 1)) * 95))))
        with _JOBS_LOCK:
            rec = _ACTIVE_JOBS.get(job_id)
            if rec:
                st = rec["status"]
                st["status"] = "running"
                st["stage"] = msg
                st["percent"] = pct
                st["updated_at"] = utc_now_iso()
                st["elapsed_seconds"] = round(time.perf_counter() - started_perf, 2)
                st["provider_calls"] = _live_provider_calls(tracer)
                _write_status(job_dir, st)

    def _worker() -> None:
        _on_progress(0, len(resolved_bids) + 2, "Decomposing specification requirements")
        try:
            report = run_leveling(
                spec_path=s_path,
                bid_paths=resolved_bids,
                project_context=project_context,
                compliance_options=compliance_options,
                llm=llm,
                tracer=tracer,
                progress_cb=_on_progress,
            )
            result_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS.get(job_id)
                if rec:
                    st = rec["status"]
                    st["status"] = "completed"
                    st["stage"] = "Completed"
                    st["percent"] = 100
                    st["updated_at"] = utc_now_iso()
                    st["elapsed_seconds"] = round(time.perf_counter() - started_perf, 2)
                    st["provider_calls"] = _live_provider_calls(tracer)
                    _write_status(job_dir, st)
        except Exception as exc:
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS.get(job_id)
                if rec:
                    st = rec["status"]
                    st["status"] = "failed"
                    st["stage"] = "Failed"
                    st["updated_at"] = utc_now_iso()
                    st["elapsed_seconds"] = round(time.perf_counter() - started_perf, 2)
                    st["provider_calls"] = _live_provider_calls(tracer)
                    st["error"] = f"{type(exc).__name__}: {exc}"
                    _write_status(job_dir, st)

    t = threading.Thread(target=_worker, name=f"specproof-lvl-{job_id}", daemon=True)
    with _JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = {
            "job_dir": job_dir,
            "tracer": tracer,
            "started_perf": started_perf,
            "status": init_status,
            "thread": t,
        }
    t.start()
    return {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "job_type": "leveling",
        "status": "queued",
        "job_dir": str(job_dir),
    }


def start_compliance_job(
    spec_path: Optional[str] = None,
    supplier_path: Optional[str] = None,
    options: Optional[ComplianceOptions] = None,
    spec_b64: Optional[str] = None,
    spec_filename: Optional[str] = None,
    supplier_b64: Optional[str] = None,
    supplier_filename: Optional[str] = None,
    pin_provider: Optional[str] = None,
) -> dict[str, Any]:
    """Persist inputs and spawn a background thread for `run_compliance`, returning job metadata immediately."""
    from specproof.compliance.pipeline import run_compliance
    from specproof.llm.client import LLMClient

    job_id = uuid.uuid4().hex[:12]
    job_dir = _jobs_root() / job_id
    inputs_dir = job_dir / "inputs"
    job_dir.mkdir(parents=True, exist_ok=True)

    s_path = materialize_mcp_input(inputs_dir, spec_path, spec_b64, spec_filename, "spec")
    sup_path = materialize_mcp_input(
        inputs_dir, supplier_path, supplier_b64, supplier_filename, "supplier"
    )

    tracer = RunTracer(run_id=job_id, stream_stderr=False)
    llm = (
        LLMClient(tracer=tracer, pin_provider=pin_provider, allow_failover=False)
        if pin_provider
        else LLMClient(tracer=tracer)
    )
    started_perf = time.perf_counter()
    result_path = job_dir / "result.json"

    init_status: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "job_type": "compliance",
        "status": "queued",
        "stage": "Queued",
        "percent": 0,
        "started_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "elapsed_seconds": 0.0,
        "provider_calls": _live_provider_calls(tracer),
        "error": None,
        "result_path": str(result_path),
    }
    _write_status(job_dir, init_status)

    def _on_progress(step_idx: int, total_steps: int, msg: str) -> None:
        pct = int(min(98, max(5, round((step_idx / max(total_steps, 1)) * 95))))
        with _JOBS_LOCK:
            rec = _ACTIVE_JOBS.get(job_id)
            if rec:
                st = rec["status"]
                st["status"] = "running"
                st["stage"] = msg
                st["percent"] = pct
                st["updated_at"] = utc_now_iso()
                st["elapsed_seconds"] = round(time.perf_counter() - started_perf, 2)
                st["provider_calls"] = _live_provider_calls(tracer)
                _write_status(job_dir, st)

    def _worker() -> None:
        _on_progress(1, 100, "Starting compliance pipeline")
        try:
            report = run_compliance(
                spec_path=s_path,
                supplier_path=sup_path,
                options=options,
                llm=llm,
                tracer=tracer,
                progress_cb=_on_progress,
            )
            result_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS.get(job_id)
                if rec:
                    st = rec["status"]
                    st["status"] = "completed"
                    st["stage"] = "Completed"
                    st["percent"] = 100
                    st["updated_at"] = utc_now_iso()
                    st["elapsed_seconds"] = round(time.perf_counter() - started_perf, 2)
                    st["provider_calls"] = _live_provider_calls(tracer)
                    _write_status(job_dir, st)
        except Exception as exc:
            with _JOBS_LOCK:
                rec = _ACTIVE_JOBS.get(job_id)
                if rec:
                    st = rec["status"]
                    st["status"] = "failed"
                    st["stage"] = "Failed"
                    st["updated_at"] = utc_now_iso()
                    st["elapsed_seconds"] = round(time.perf_counter() - started_perf, 2)
                    st["provider_calls"] = _live_provider_calls(tracer)
                    st["error"] = f"{type(exc).__name__}: {exc}"
                    _write_status(job_dir, st)

    t = threading.Thread(target=_worker, name=f"specproof-comp-{job_id}", daemon=True)
    with _JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = {
            "job_dir": job_dir,
            "tracer": tracer,
            "started_perf": started_perf,
            "status": init_status,
            "thread": t,
        }
    t.start()
    return {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "job_type": "compliance",
        "status": "queued",
        "job_dir": str(job_dir),
    }


def read_job_status(job_id: str) -> dict[str, Any]:
    """Return live status (stage, percent, elapsed_seconds, provider_calls) for a job."""
    with _JOBS_LOCK:
        rec = _ACTIVE_JOBS.get(job_id)
        if rec:
            st = dict(rec["status"])
            if st["status"] in ("queued", "running"):
                st["elapsed_seconds"] = round(time.perf_counter() - rec["started_perf"], 2)
            st["provider_calls"] = _live_provider_calls(rec["tracer"])
            return st

    status_path = _jobs_root() / job_id / "status.json"
    if not status_path.exists():
        raise FileNotFoundError(f"Unknown MCP job_id: {job_id}")
    return json.loads(status_path.read_text(encoding="utf-8"))


def read_job_result(job_id: str) -> dict[str, Any]:
    """Return the persisted result JSON for a completed job, or status/error payload if not complete."""
    st = read_job_status(job_id)
    if st.get("status") == "completed":
        rp = Path(st["result_path"])
        if rp.exists():
            return json.loads(rp.read_text(encoding="utf-8"))
    if st.get("status") == "failed":
        return {
            "schema_version": SCHEMA_VERSION,
            "job_id": job_id,
            "status": "failed",
            "ready": False,
            "error": st.get("error"),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "status": st.get("status"),
        "stage": st.get("stage"),
        "percent": st.get("percent"),
        "ready": False,
    }

