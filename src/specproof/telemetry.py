"""Run telemetry, structured JSONL step tracing, token accounting, and cost estimation."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml

from specproof.config import get_settings


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def hash_obj(obj: Any) -> str:
    """Deterministic short SHA-256 hash of a JSON-serializable object or string."""
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
    else:
        raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_pricing_table(pricing_path: Optional[Path] = None) -> dict[str, dict[str, float]]:
    """Load paid-equivalent pricing estimates from config/pricing.yaml."""
    path = pricing_path or get_settings().pricing_path
    if not path.exists():
        return {"default": {"input_per_1m": 0.25, "output_per_1m": 0.75}}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("pricing", {"default": {"input_per_1m": 0.25, "output_per_1m": 0.75}})


class RunTracer:
    """Collects step-by-step JSONL trace events, latency, token usage, and cost estimates."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        trace_dir: Optional[Path] = None,
        stream_stderr: bool = True,
    ) -> None:
        settings = get_settings()
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.trace_dir = trace_dir or settings.trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.trace_dir / f"trace_{self.run_id}.jsonl"
        self.stream_stderr = stream_stderr
        self.started_at = time.perf_counter()
        self.tokens_in = 0
        self.tokens_out = 0
        self.llm_calls = 0
        self.providers_used: dict[str, int] = {}
        self.models_used: dict[str, int] = {}
        self._per_provider: dict[str, dict[str, Any]] = {}
        self.http_429_count: int = 0
        self._lock = threading.Lock()
        self._pricing = load_pricing_table(settings.pricing_path)
        self._paid_equiv_usd = 0.0

    def estimate_call_cost(self, model: str, tokens_in: int, tokens_out: int) -> float:
        """Compute paid-equivalent USD estimate for a single LLM call."""
        rates = self._pricing.get(model) or self._pricing.get("default", {"input_per_1m": 0.25, "output_per_1m": 0.75})
        cost = (tokens_in / 1_000_000.0) * float(rates.get("input_per_1m", 0.25)) + (
            tokens_out / 1_000_000.0
        ) * float(rates.get("output_per_1m", 0.75))
        return round(cost, 8)

    def log_step(
        self,
        step: str,
        inputs: Any = None,
        outputs: Any = None,
        latency_s: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        status: str = "ok",
        error: Optional[str] = None,
    ) -> None:
        """Append a structured trace event to the JSONL log and update run counters."""
        is_429 = bool(error and "429" in error)
        event = {
            "ts": utc_now_iso(),
            "run_id": self.run_id,
            "step": step,
            "status": status,
            "input_hash": hash_obj(inputs) if inputs is not None else None,
            "inputs_summary": inputs if isinstance(inputs, dict) else {"value": str(inputs)[:200]} if inputs is not None else None,
            "outputs_summary": outputs if isinstance(outputs, dict) else {"value": str(outputs)[:200]} if outputs is not None else None,
            "latency_s": round(latency_s, 4),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "model": model,
            "provider": provider,
            "error": error,
        }
        with self._lock:
            if model or provider:
                self.llm_calls += 1
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            if is_429:
                self.http_429_count += 1
            if provider:
                p_entry = self._per_provider.setdefault(
                    provider,
                    {
                        "calls": 0,
                        "failures": 0,
                        "http_429": 0,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "total_tokens": 0,
                        "seconds": 0.0,
                        "models": [],
                    },
                )
                p_entry["seconds"] = round(p_entry["seconds"] + latency_s, 4)
                p_entry["tokens_in"] += tokens_in
                p_entry["tokens_out"] += tokens_out
                p_entry["total_tokens"] += tokens_in + tokens_out
                if model and model not in p_entry["models"]:
                    p_entry["models"].append(model)
                if is_429:
                    p_entry["http_429"] += 1
                if status == "ok":
                    p_entry["calls"] += 1
                    self.providers_used[provider] = self.providers_used.get(provider, 0) + 1
                elif status in ("error", "retry"):
                    p_entry["failures"] += 1
            if model and status == "ok":
                self.models_used[model] = self.models_used.get(model, 0) + 1
                self._paid_equiv_usd += self.estimate_call_cost(model, tokens_in, tokens_out)

            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, default=str) + "\n")
            if self.stream_stderr and (status in ("error", "retry") or error):
                sys.stderr.write(f"[specproof:{self.run_id}] [{status.upper()}] {step} ({latency_s:.2f}s): {error}\n")
                sys.stderr.flush()

    @contextmanager
    def step(self, name: str, inputs: Any = None) -> Iterator[dict[str, Any]]:
        """Context manager to time and trace a pipeline step to both JSONL and stderr."""
        t0 = time.perf_counter()
        meta: dict[str, Any] = {"outputs": None, "status": "ok", "error": None}
        if self.stream_stderr:
            sys.stderr.write(f"[specproof:{self.run_id}] [START] {name}\n")
            sys.stderr.flush()
        self.log_step(step=f"{name}:start", inputs=inputs, status="start")
        try:
            yield meta
        except Exception as exc:
            meta["status"] = "error"
            meta["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            dt = time.perf_counter() - t0
            if self.stream_stderr:
                state = meta.get("status", "ok").upper()
                err_s = f" | {meta['error']}" if meta.get("error") else ""
                sys.stderr.write(f"[specproof:{self.run_id}] [{state}] {name} ({dt:.2f}s){err_s}\n")
                sys.stderr.flush()
            self.log_step(
                step=name,
                inputs=inputs,
                outputs=meta.get("outputs"),
                latency_s=dt,
                status=meta.get("status", "ok"),
                error=meta.get("error"),
            )

    def cost_latency_summary(self) -> dict[str, Any]:
        """Return aggregate cost and latency metrics plus per-provider breakdown."""
        with self._lock:
            wall_s = round(time.perf_counter() - self.started_at, 3)
            per_provider = {
                k: {**v, "seconds": round(v["seconds"], 3)}
                for k, v in self._per_provider.items()
            }
            return {
                "wall_seconds": wall_s,
                "llm_calls": self.llm_calls,
                "http_429_count": self.http_429_count,
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "total_tokens": self.tokens_in + self.tokens_out,
                "actual_cost_usd": 0.0,
                "paid_equivalent_estimate_usd": round(self._paid_equiv_usd, 6),
                "per_provider": per_provider,
                "pricing_note": "Estimated using config/pricing.yaml reference rates; actual free-tier cost = $0.",
            }

    def model_info_summary(self) -> dict[str, Any]:
        """Return providers and models observed during this run."""
        with self._lock:
            provs = dict(self.providers_used)
            mods = dict(self.models_used)
        return {
            "providers_used": provs,
            "models_used": mods,
            "primary_provider": max(provs, key=provs.get) if provs else None,
            "primary_model": max(mods, key=mods.get) if mods else None,
        }

