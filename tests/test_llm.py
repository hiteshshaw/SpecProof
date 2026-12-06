"""Unit tests for LLM client failover, JSON repair retry, mock provider, and telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from specproof.llm.client import (
    AllProvidersFailedError,
    LLMClient,
    MockLLMHandler,
    NoProviderConfiguredError,
)
from specproof.llm.providers import ProviderConfig, build_provider_registry
from specproof.schemas import EntailmentLLMOutput
from specproof.telemetry import RunTracer


def test_mock_llm_client_traces_and_validates(tmp_path: Path) -> None:
    tracer = RunTracer(run_id="test_mock", trace_dir=tmp_path)
    handler = MockLLMHandler(
        responder=lambda name, vars_, msgs: json.dumps(
            {"relation": "supports", "rationale": "Exact match."}
        )
    )
    client = LLMClient(
        tracer=tracer,
        provider_names=["mock"],
        cache_enabled=False,
        mock_handler=handler,
    )
    out = client.chat_json(
        "entailment",
        {"condition_text": "2000 A", "quote": "Rated 2000 A."},
        EntailmentLLMOutput,
    )
    assert out.relation == "supports"
    assert tracer.llm_calls == 1
    assert tracer.trace_path.exists()
    lines = tracer.trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["provider"] == "mock"
    assert event["tokens_in"] > 0


def test_repair_retry_fixes_malformed_json(tmp_path: Path) -> None:
    attempts = {"n": 0}

    def flaky_responder(name: str, vars_: dict, msgs: list[dict[str, str]]) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "not valid json {"
        return '```json\n{"relation": "contradicts", "rationale": "1600 A < 2000 A."}\n```'

    tracer = RunTracer(run_id="test_repair", trace_dir=tmp_path)
    client = LLMClient(
        tracer=tracer,
        provider_names=["mock"],
        cache_enabled=False,
        mock_handler=MockLLMHandler(responder=flaky_responder),
    )
    out = client.chat_json(
        "entailment",
        {"condition_text": "2000 A", "quote": "1600 A"},
        EntailmentLLMOutput,
    )
    assert out.relation == "contradicts"
    assert attempts["n"] == 2
    assert tracer.llm_calls == 2


def test_provider_failover_when_first_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tracer = RunTracer(run_id="test_failover", trace_dir=tmp_path)
    client = LLMClient(
        tracer=tracer,
        provider_names=["mock"],
        cache_enabled=False,
        mock_handler=MockLLMHandler(
            responder=lambda name, vars_, msgs: json.dumps(
                {"relation": "neutral", "rationale": "Fallback succeeded."}
            )
        ),
    )
    bad_provider = ProviderConfig(
        name="broken",
        base_url="http://127.0.0.1:9/v1",
        api_key_env="",
        model="broken-model",
        requires_key=False,
    )
    good_provider = client.providers[0]
    client.providers = [bad_provider, good_provider]
    client.max_retries_per_provider = 0

    def fake_http(provider, messages, max_tokens, temperature):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(client, "_call_provider_http", fake_http)
    out = client.chat_json(
        "entailment",
        {"condition_text": "x", "quote": "y"},
        EntailmentLLMOutput,
    )
    assert out.relation == "neutral"
    assert tracer.providers_used.get("mock") == 1


def test_no_provider_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    tracer = RunTracer(run_id="test_nokey", trace_dir=tmp_path)
    client = LLMClient(tracer=tracer, provider_names=["gemini", "groq"], cache_enabled=False)
    with pytest.raises(NoProviderConfiguredError):
        client.chat_json(
            "entailment",
            {"condition_text": "x", "quote": "y"},
            EntailmentLLMOutput,
        )


def test_provider_defaults_and_extra_body_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    monkeypatch.delenv("NVIDIA_EXTRA_BODY", raising=False)
    reg = build_provider_registry()
    assert reg["gemini"].model == "gemini-3.8-flash"
    assert reg["nvidia"].model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert reg["nvidia"].extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    captured: dict = {}

    class _FakeResp:
        status_code = 200
        text = "{}"
        headers: dict = {}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": '{"relation":"supports","rationale":"ok"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

    class _FakeHttpClient:
        def __init__(self, timeout: float) -> None:
            captured["timeout"] = timeout

        def __enter__(self) -> "_FakeHttpClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, headers: dict, json: dict) -> _FakeResp:
            captured["url"] = url
            captured["json"] = json
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeHttpClient)
    monkeypatch.setenv("NVIDIA_API_KEY", "dummy-test-placeholder")
    tracer = RunTracer(run_id="test_nvidia_extra", trace_dir=tmp_path)
    client = LLMClient(tracer=tracer, provider_names=["nvidia"], cache_enabled=False)
    out = client.chat_json(
        "entailment",
        {"condition_text": "2000 A", "quote": "2000 A"},
        EntailmentLLMOutput,
    )
    assert out.relation == "supports"
    assert isinstance(captured["timeout"], httpx.Timeout)
    assert captured["timeout"].read == 45.0
    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    info = tracer.model_info_summary()
    assert info["primary_provider"] == "nvidia"
    assert info["primary_model"] == "nvidia/nemotron-3-ultra-550b-a55b"
    cl = tracer.cost_latency_summary()
    assert cl["per_provider"]["nvidia"]["calls"] == 1
    assert cl["per_provider"]["nvidia"]["failures"] == 0


def test_pin_provider_disables_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracer = RunTracer(run_id="test_pin", trace_dir=tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "dummy-nv")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-gq")
    client = LLMClient(
        tracer=tracer,
        pin_provider="nvidia",
        allow_failover=False,
        max_retries_per_provider=0,
    )
    assert len(client.providers) == 1
    assert client.providers[0].name == "nvidia"

    def fail_http(provider, messages, max_tokens, temperature):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(client, "_call_provider_http", fail_http)
    with pytest.raises(AllProvidersFailedError):
        client.chat_json(
            "entailment",
            {"condition_text": "x", "quote": "y"},
            EntailmentLLMOutput,
        )
    cl = tracer.cost_latency_summary()
    assert cl["per_provider"]["nvidia"]["failures"] == 1
    assert "groq" not in cl["per_provider"]



