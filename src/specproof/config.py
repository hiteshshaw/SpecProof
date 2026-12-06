"""Configuration loading, environment defaults, and runtime thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
PROMPTS_DIR = Path(__file__).resolve().parent / "llm" / "prompts"


@dataclass
class Settings:
    """Runtime settings populated from environment variables."""

    llm_providers: list[str] = field(
        default_factory=lambda: [
            p.strip()
            for p in os.getenv("LLM_PROVIDERS", "nvidia,groq,gemini,openrouter").split(",")
            if p.strip()
        ]
    )
    max_requirements: int = field(
        default_factory=lambda: int(os.getenv("SPECPROOF_MAX_REQUIREMENTS", "60"))
    )
    abstain_threshold: float = field(
        default_factory=lambda: float(os.getenv("SPECPROOF_ABSTAIN_THRESHOLD", "0.65"))
    )
    use_dense: bool = field(default_factory=lambda: os.getenv("SPECPROOF_DENSE", "1") != "0")
    embed_model: str = field(
        default_factory=lambda: os.getenv("SPECPROOF_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    )
    cache_enabled: bool = field(default_factory=lambda: os.getenv("SPECPROOF_CACHE", "0") == "1")
    cache_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SPECPROOF_CACHE_DIR", str(REPO_ROOT / ".specproof_cache")))
    )
    trace_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SPECPROOF_TRACE_DIR", str(REPO_ROOT / "runs")))
    )
    calibration_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SPECPROOF_CALIBRATION_PATH", str(CONFIG_DIR / "calibration.json"))
        )
    )
    pricing_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SPECPROOF_PRICING_PATH", str(CONFIG_DIR / "pricing.yaml"))
        )
    )
    fuzzy_quote_threshold: float = field(
        default_factory=lambda: float(os.getenv("SPECPROOF_FUZZY_THRESHOLD", "0.92"))
    )
    retrieval_top_k: int = field(default_factory=lambda: int(os.getenv("SPECPROOF_TOP_K", "5")))
    assumed_award_offset_days: int = field(
        default_factory=lambda: int(os.getenv("SPECPROOF_AWARD_OFFSET_DAYS", "14"))
    )
    max_review_share_for_award: float = field(
        default_factory=lambda: float(os.getenv("SPECPROOF_MAX_REVIEW_SHARE_FOR_AWARD", "0.25"))
    )
    max_concurrency: int = field(default_factory=lambda: int(os.getenv("SPECPROOF_MAX_CONCURRENCY", "1")))


def get_settings() -> Settings:
    """Return a fresh Settings snapshot reflecting current environment variables."""
    return Settings()

