"""Failover OpenAI-compatible LLM client with structured JSON validation and telemetry."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from specproof.config import PROMPTS_DIR, get_settings
from specproof.llm.cache import DiskCache
from specproof.llm.providers import ProviderConfig, get_active_providers
from specproof.telemetry import RunTracer

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Base error for LLM invocation or structured output validation failures."""


class NoProviderConfiguredError(LLMError):
    """Raised when no LLM provider has valid credentials configured."""


class AllProvidersFailedError(LLMError):
    """Raised when every configured provider failed or returned invalid output."""


class _RateLimiter:
    """Thread-safe sliding-window requests-per-minute limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timestamps: dict[str, deque[float]] = {}

    def acquire(self, provider: str, max_rpm: int) -> None:
        if max_rpm <= 0:
            return
        while True:
            with self._lock:
                dq = self._timestamps.setdefault(provider, deque())
                now = time.monotonic()
                while dq and now - dq[0] >= 60.0:
                    dq.popleft()
                if len(dq) < max_rpm:
                    dq.append(now)
                    return
                wait_s = max(0.05, 60.0 - (now - dq[0]))
            time.sleep(min(wait_s, 5.0))


def load_prompt_template(prompt_name: str, prompts_dir: Path = PROMPTS_DIR) -> tuple[str, str]:
    """Load `=== SYSTEM ===` and `=== USER ===` blocks from prompts/<name>.md."""
    path = prompts_dir / f"{prompt_name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    raw = path.read_text(encoding="utf-8")
    sys_match = re.search(r"===\s*SYSTEM\s*===\s*(.*?)\s*===\s*USER\s*===\s*(.*)", raw, re.DOTALL)
    if not sys_match:
        raise ValueError(f"Malformed prompt template (missing SYSTEM/USER headers): {path}")
    return sys_match.group(1).strip(), sys_match.group(2).strip()


def _extract_json_text(raw: str) -> str:
    """Strip markdown code fences if present and isolate JSON payload."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # If text has leading/trailing prose, find first { or [
    if not text.startswith("{") and not text.startswith("["):
        idx_obj = text.find("{")
        idx_arr = text.find("[")
        candidates = [i for i in (idx_obj, idx_arr) if i != -1]
        if candidates:
            start = min(candidates)
            end = max(text.rfind("}"), text.rfind("]"))
            if end > start:
                text = text[start : end + 1]
    return text


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockLLMHandler:
    """Deterministic in-process mock handler for unit/integration tests."""

    def __init__(
        self,
        responder: Optional[Callable[[str, dict[str, Any], list[dict[str, str]]], str]] = None,
    ) -> None:
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        prompt_name: str,
        variables: dict[str, Any],
        messages: list[dict[str, str]],
    ) -> tuple[str, int, int]:
        self.calls.append({"prompt_name": prompt_name, "variables": variables, "messages": messages})
        if self.responder is not None:
            content = self.responder(prompt_name, variables, messages)
        else:
            content = self._default_response(prompt_name, variables)
        tin = sum(_estimate_tokens(m["content"]) for m in messages)
        tout = _estimate_tokens(content)
        return content, tin, tout

    @staticmethod
    def _default_response(prompt_name: str, variables: dict[str, Any]) -> str:
        if prompt_name == "requirement_decomposition":
            text = str(variables.get("text", ""))
            mandatory = any(w in text.lower() for w in ("shall", "must", "is required", "provide"))
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": text[:200],
                            "kind": "text",
                            "mandatory": mandatory,
                            "attribute": None,
                            "operator": None,
                            "required_value": None,
                            "required_unit": None,
                            "source_span": text[:120],
                        }
                    ]
                    if text.strip()
                    else []
                }
            )
        if prompt_name == "judge":
            return json.dumps(
                {
                    "status": "needs_human_review",
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "Mock judge default: requires explicit test fixture response.",
                    "self_confidence": 0.5,
                    "review_reason": "other",
                }
            )
        if prompt_name == "entailment":
            return json.dumps({"relation": "neutral", "rationale": "Mock entailment default."})
        if prompt_name == "scope_classification":
            return json.dumps(
                {
                    "state": "not_stated",
                    "quote": None,
                    "chunk_id": None,
                    "note": "Not stated in provided chunks.",
                    "self_confidence": 0.8,
                }
            )
        if prompt_name == "bid_extraction":
            return json.dumps({})
        if prompt_name == "rationale_phrasing":
            return json.dumps({"reasons": ["Ranked deterministically from verified facts."]})
        return "{}"


class LLMClient:
    """Structured JSON LLM client with multi-provider failover, retries, and trace logging."""

    def __init__(
        self,
        tracer: Optional[RunTracer] = None,
        provider_names: Optional[list[str]] = None,
        cache_enabled: Optional[bool] = None,
        mock_handler: Optional[MockLLMHandler] = None,
        timeout_s: float = 45.0,
        max_retries_per_provider: int = 1,
        pin_provider: Optional[str] = None,
        allow_failover: bool = True,
        max_concurrency: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.tracer = tracer or RunTracer()
        if pin_provider:
            self.provider_names = [pin_provider.strip().lower()]
            self.allow_failover = False
        else:
            self.provider_names = (
                provider_names if provider_names is not None else settings.llm_providers
            )
            self.allow_failover = allow_failover
        self.providers = get_active_providers(self.provider_names)
        if not self.allow_failover and len(self.providers) > 1:
            self.providers = self.providers[:1]
        self.cache = DiskCache(
            settings.cache_dir,
            enabled=settings.cache_enabled if cache_enabled is None else cache_enabled,
        )
        self.mock_handler = mock_handler or MockLLMHandler()
        self.timeout_s = timeout_s
        self.max_retries_per_provider = max_retries_per_provider
        self.max_concurrency = max(
            1, max_concurrency if max_concurrency is not None else settings.max_concurrency
        )
        self._rate_limiter = _RateLimiter()
        self._semaphore = threading.Semaphore(self.max_concurrency)
        self._backoff_lock = threading.Lock()
        self._cooldown_until: dict[str, float] = {}
        self._provider_backoff_until: dict[str, float] = {}

    def _call_provider_http(
        self,
        provider: ProviderConfig,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        """Execute one OpenAI-compatible chat completion HTTP request."""
        self._rate_limiter.acquire(provider.name, provider.max_rpm)
        url = f"{provider.base_url}/chat/completions"
        headers = {"Content-Type": "application/json", **provider.extra_headers}
        key = provider.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"

        payload: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if provider.extra_body:
            for k, v in provider.extra_body.items():
                if k not in ("model", "messages", "temperature", "max_tokens"):
                    payload[k] = v

        with httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=15.0)) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and "response_format" in resp.text:
                # Some free-tier models reject response_format; retry once without it.
                payload.pop("response_format", None)
                resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"Empty choices returned by {provider.name}")
        content = choices[0].get("message", {}).get("content", "")
        usage = data.get("usage") or {}
        tin = int(usage.get("prompt_tokens") or sum(_estimate_tokens(m["content"]) for m in messages))
        tout = int(usage.get("completion_tokens") or _estimate_tokens(content))
        return content, tin, tout

    def _invoke_with_failover(
        self,
        messages: list[dict[str, str]],
        prompt_name: str,
        variables: dict[str, Any],
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, ProviderConfig, int, int, float]:
        """Try active providers in priority order with bounded backoff."""
        if not self.providers:
            raise NoProviderConfiguredError(
                "No LLM provider configured with an API key. Set GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENROUTER_API_KEY, or set LLM_PROVIDERS=local (or mock for tests)."
            )

        errors: list[str] = []
        now = time.monotonic()
        healthy = [p for p in self.providers if self._cooldown_until.get(p.name, 0.0) <= now]
        cooled = [p for p in self.providers if self._cooldown_until.get(p.name, 0.0) > now]
        ordered_providers = healthy + cooled
        if not self.allow_failover:
            ordered_providers = self.providers[:1]

        for provider in ordered_providers:
            max_attempts = max(self.max_retries_per_provider, 2) + 1
            for attempt in range(max_attempts):
                # Provider-aware shared backoff gate before acquiring semaphore slot
                with self._backoff_lock:
                    wait_until = self._provider_backoff_until.get(provider.name, 0.0)
                rem = wait_until - time.monotonic()
                if rem > 0:
                    time.sleep(min(rem, 15.0))

                t0 = time.perf_counter()
                try:
                    with self._semaphore:
                        if provider.name == "mock":
                            content, tin, tout = self.mock_handler(prompt_name, variables, messages)
                        else:
                            content, tin, tout = self._call_provider_http(
                                provider, messages, max_tokens, temperature
                            )
                    dt = time.perf_counter() - t0
                    with self._backoff_lock:
                        self._cooldown_until.pop(provider.name, None)
                    return content, provider, tin, tout, dt
                except httpx.HTTPStatusError as exc:
                    dt = time.perf_counter() - t0
                    code = exc.response.status_code
                    raw_err = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", exc.response.text[:200])
                    msg = f"{provider.name} HTTP {code}: {raw_err}"
                    errors.append(msg)
                    is_429 = code == 429
                    is_transient = code in (429, 500, 502, 503, 504)
                    self.tracer.log_step(
                        step=f"llm:{prompt_name}",
                        inputs={"attempt": attempt},
                        latency_s=dt,
                        model=provider.model,
                        provider=provider.name,
                        status="retry" if is_transient else "error",
                        error=msg,
                    )
                    allowed_attempts = max(self.max_retries_per_provider, 2) if is_429 else self.max_retries_per_provider
                    if is_transient and attempt < allowed_attempts:
                        retry_after = exc.response.headers.get("Retry-After")
                        if retry_after and retry_after.replace(".", "", 1).isdigit():
                            wait_s = min(float(retry_after), 15.0)
                        elif is_429:
                            rpm_factor = 60.0 / max(provider.max_rpm, 15)
                            wait_s = min(15.0, max(rpm_factor, 2.0) * (2**attempt) + random.uniform(0.2, 0.7))
                        else:
                            wait_s = 1.5 * (2**attempt)
                        if is_429:
                            with self._backoff_lock:
                                self._provider_backoff_until[provider.name] = max(
                                    self._provider_backoff_until.get(provider.name, 0.0),
                                    time.monotonic() + wait_s,
                                )
                        time.sleep(wait_s)
                        continue
                    with self._backoff_lock:
                        self._cooldown_until[provider.name] = time.monotonic() + 180.0
                    break  # non-retryable or exhausted -> failover
                except Exception as exc:
                    dt = time.perf_counter() - t0
                    msg = f"{provider.name} {type(exc).__name__}: {exc}"
                    errors.append(msg)
                    self.tracer.log_step(
                        step=f"llm:{prompt_name}",
                        inputs={"attempt": attempt},
                        latency_s=dt,
                        model=provider.model,
                        provider=provider.name,
                        status="error",
                        error=msg,
                    )
                    if attempt < self.max_retries_per_provider:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    with self._backoff_lock:
                        self._cooldown_until[provider.name] = time.monotonic() + 180.0
                    break

        raise AllProvidersFailedError("All providers failed: " + " | ".join(errors))

    def chat_json(
        self,
        prompt_name: str,
        variables: dict[str, Any],
        schema_model: Type[T],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> T:
        """Render prompt, call LLM with failover, parse & validate against Pydantic schema."""
        system_tmpl, user_tmpl = load_prompt_template(prompt_name)
        system_msg = system_tmpl.format(**variables) if "{" in system_tmpl else system_tmpl
        user_msg = user_tmpl.format(**variables)
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        cache_key = DiskCache.make_key(prompt_name, messages, schema_model.__name__, temperature)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return schema_model.model_validate(cached)

        raw_content, provider, tin, tout, dt = self._invoke_with_failover(
            messages=messages,
            prompt_name=prompt_name,
            variables=variables,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.tracer.log_step(
            step=f"llm:{prompt_name}",
            inputs={"prompt_name": prompt_name, "schema": schema_model.__name__},
            outputs={"chars": len(raw_content)},
            latency_s=dt,
            tokens_in=tin,
            tokens_out=tout,
            model=provider.model,
            provider=provider.name,
            status="ok",
        )

        last_err: Optional[Exception] = None
        for repair_idx in range(2):
            try:
                cleaned = _extract_json_text(raw_content)
                parsed = json.loads(cleaned)
                validated = schema_model.model_validate(parsed)
                self.cache.set(cache_key, validated.model_dump())
                return validated
            except (json.JSONDecodeError, ValidationError) as exc:
                last_err = exc
                if repair_idx == 1:
                    break
                # One repair retry with the validation error
                repair_messages = messages + [
                    {"role": "assistant", "content": raw_content},
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON failed validation with error:\n{exc}\n"
                            "Return ONLY corrected valid JSON matching the required schema."
                        ),
                    },
                ]
                raw_content, provider, tin2, tout2, dt2 = self._invoke_with_failover(
                    messages=repair_messages,
                    prompt_name=f"{prompt_name}:repair",
                    variables=variables,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                self.tracer.log_step(
                    step=f"llm:{prompt_name}:repair",
                    inputs={"error": str(exc)[:200]},
                    outputs={"chars": len(raw_content)},
                    latency_s=dt2,
                    tokens_in=tin2,
                    tokens_out=tout2,
                    model=provider.model,
                    provider=provider.name,
                    status="ok",
                )

        raise LLMError(f"Structured output validation failed after repair retry: {last_err}")

