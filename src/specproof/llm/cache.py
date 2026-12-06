"""Optional disk cache for development LLM calls (OFF by default)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional


class DiskCache:
    """Simple JSON file cache keyed by provider-agnostic prompt + schema + temperature."""

    def __init__(self, cache_dir: Path, enabled: bool = False) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        prompt_name: str,
        messages: list[dict[str, str]],
        schema_name: str,
        temperature: float,
    ) -> str:
        payload = json.dumps(
            {
                "prompt_name": prompt_name,
                "messages": messages,
                "schema_name": schema_name,
                "temperature": temperature,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get(self, key: str) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, indent=2), encoding="utf-8")

