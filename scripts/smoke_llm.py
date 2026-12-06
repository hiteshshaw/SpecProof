"""Provider smoke test for configured LLM_PROVIDERS.

Sends one tiny JSON-only request per provider with a configured key, validates
the JSON response, and prints provider, model, OK/FAIL, latency, and safe errors.
Never prints API keys or request headers.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from specproof.llm.client import LLMClient
from specproof.llm.providers import build_provider_registry
from specproof.telemetry import RunTracer


class _SmokeOK(BaseModel):
    ok: bool


def _sanitize_error(msg: str) -> str:
    msg = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", msg)
    msg = re.sub(r"(AIza|nvapi-|gsk_|sk-or-)[A-Za-z0-9._\-]+", "[REDACTED_KEY]", msg)
    return msg.replace("\n", " ")[:200]


def main() -> int:
    load_dotenv(override=True)
    raw_list = os.getenv("LLM_PROVIDERS", "gemini,nvidia,groq,openrouter")
    provider_names = [p.strip().lower() for p in raw_list.split(",") if p.strip()]
    registry = build_provider_registry()

    any_tested = False
    any_failed = False

    with tempfile.TemporaryDirectory() as tmp_dir:
        for name in provider_names:
            cfg = registry.get(name)
            if not cfg:
                print(f"{name:12s} | {'(unknown)':40s} | skipped: unknown provider")
                continue
            if not cfg.is_available():
                print(f"{cfg.name:12s} | {cfg.model:40s} | skipped: no key")
                continue

            any_tested = True
            tracer = RunTracer(run_id=f"smoke_{cfg.name}", trace_dir=Path(tmp_dir))
            client = LLMClient(
                tracer=tracer,
                provider_names=[cfg.name],
                cache_enabled=False,
                timeout_s=60.0,
                max_retries_per_provider=0,
            )
            t0 = time.perf_counter()
            try:
                res = client.chat_json("smoke_ok", {}, _SmokeOK, max_tokens=64, temperature=0.0)
                dt = time.perf_counter() - t0
                info = tracer.model_info_summary()
                if res.ok is True:
                    print(
                        f"{info['primary_provider'] or cfg.name:12s} | "
                        f"{info['primary_model'] or cfg.model:40s} | OK   | {dt:.2f}s"
                    )
                else:
                    any_failed = True
                    print(
                        f"{cfg.name:12s} | {cfg.model:40s} | FAIL | {dt:.2f}s | ValueError: ok=false"
                    )
            except Exception as exc:
                dt = time.perf_counter() - t0
                any_failed = True
                err_txt = _sanitize_error(f"{type(exc).__name__}: {exc}")
                print(f"{cfg.name:12s} | {cfg.model:40s} | FAIL | {dt:.2f}s | {err_txt}")

    if not any_tested:
        print("No providers had API keys configured in .env; nothing tested.")
        return 0
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

