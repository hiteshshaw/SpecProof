"""Provider registry and environment-driven configuration for OpenAI-compatible LLMs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional


def _parse_extra_body(env_var: str, default: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Parse optional `<PROVIDER>_EXTRA_BODY` JSON object from environment."""
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return dict(default) if default else {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return dict(default) if default else {}


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for a single LLM provider."""

    name: str
    base_url: str
    api_key_env: str
    model: str
    max_rpm: int = 30
    supports_json_schema: bool = False
    requires_key: bool = True
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)

    def api_key(self) -> Optional[str]:
        """Return API key from environment if set and non-empty."""
        if not self.api_key_env:
            return None
        val = os.getenv(self.api_key_env, "").strip()
        return val or None

    def is_available(self) -> bool:
        """True if this provider can be invoked right now."""
        if not self.requires_key:
            return True
        return self.api_key() is not None


def build_provider_registry() -> dict[str, ProviderConfig]:
    """Build the provider registry reading current environment variable overrides."""
    return {
        "gemini": ProviderConfig(
            name="gemini",
            base_url=os.getenv(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ).rstrip("/"),
            api_key_env="GEMINI_API_KEY",
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            max_rpm=int(os.getenv("GEMINI_MAX_RPM", "15")),
            supports_json_schema=False,
            extra_body=_parse_extra_body("GEMINI_EXTRA_BODY"),
        ),
        "nvidia": ProviderConfig(
            name="nvidia",
            base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/"),
            api_key_env="NVIDIA_API_KEY",
            model=os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            max_rpm=int(os.getenv("NVIDIA_MAX_RPM", "20")),
            extra_body=_parse_extra_body(
                "NVIDIA_EXTRA_BODY",
                default={"chat_template_kwargs": {"enable_thinking": False}},
            ),
        ),
        "groq": ProviderConfig(
            name="groq",
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
            api_key_env="GROQ_API_KEY",
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            max_rpm=int(os.getenv("GROQ_MAX_RPM", "30")),
            supports_json_schema=False,
            extra_body=_parse_extra_body("GROQ_EXTRA_BODY"),
        ),
        "openrouter": ProviderConfig(
            name="openrouter",
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            api_key_env="OPENROUTER_API_KEY",
            model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
            max_rpm=int(os.getenv("OPENROUTER_MAX_RPM", "20")),
            supports_json_schema=False,
            extra_headers={
                "HTTP-Referer": "https://github.com/specproof/specproof",
                "X-Title": "SpecProof",
            },
            extra_body=_parse_extra_body("OPENROUTER_EXTRA_BODY"),
        ),
        "cerebras": ProviderConfig(
            name="cerebras",
            base_url=os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1").rstrip("/"),
            api_key_env="CEREBRAS_API_KEY",
            model=os.getenv("CEREBRAS_MODEL", "llama-3.3-70b"),
            max_rpm=int(os.getenv("CEREBRAS_MAX_RPM", "30")),
            extra_body=_parse_extra_body("CEREBRAS_EXTRA_BODY"),
        ),
        "mistral": ProviderConfig(
            name="mistral",
            base_url=os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1").rstrip("/"),
            api_key_env="MISTRAL_API_KEY",
            model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
            max_rpm=int(os.getenv("MISTRAL_MAX_RPM", "20")),
            extra_body=_parse_extra_body("MISTRAL_EXTRA_BODY"),
        ),
        "github": ProviderConfig(
            name="github",
            base_url=os.getenv(
                "GITHUB_BASE_URL", "https://models.inference.ai.azure.com"
            ).rstrip("/"),
            api_key_env="GITHUB_TOKEN",
            model=os.getenv("GITHUB_MODEL", "gpt-4o-mini"),
            max_rpm=int(os.getenv("GITHUB_MAX_RPM", "15")),
            extra_body=_parse_extra_body("GITHUB_EXTRA_BODY"),
        ),
        "local": ProviderConfig(
            name="local",
            base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
            api_key_env="LOCAL_API_KEY",
            model=os.getenv("LOCAL_MODEL", "llama3.2"),
            max_rpm=int(os.getenv("LOCAL_MAX_RPM", "120")),
            requires_key=False,
            extra_body=_parse_extra_body("LOCAL_EXTRA_BODY"),
        ),
        "mock": ProviderConfig(
            name="mock",
            base_url="mock://in-process",
            api_key_env="",
            model="mock-deterministic-v1",
            max_rpm=10000,
            requires_key=False,
        ),
    }


def get_active_providers(provider_names: list[str]) -> list[ProviderConfig]:
    """Return ordered list of ProviderConfig objects that have keys (or require none)."""
    registry = build_provider_registry()
    active: list[ProviderConfig] = []
    for name in provider_names:
        cfg = registry.get(name.lower())
        if cfg and cfg.is_available():
            active.append(cfg)
    return active


def provider_health_report(provider_names: list[str]) -> list[dict[str, object]]:
    """Summarize configured providers without exposing secret keys."""
    registry = build_provider_registry()
    rows: list[dict[str, object]] = []
    for name in provider_names:
        cfg = registry.get(name.lower())
        if not cfg:
            rows.append({"name": name, "known": False, "available": False})
            continue
        rows.append(
            {
                "name": cfg.name,
                "known": True,
                "available": cfg.is_available(),
                "model": cfg.model,
                "base_url": cfg.base_url,
                "key_env": cfg.api_key_env or None,
                "extra_body_keys": sorted(cfg.extra_body.keys()),
            }
        )
    return rows
