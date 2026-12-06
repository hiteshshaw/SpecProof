"""BM25 lexical retriever over document chunks."""

from __future__ import annotations

import re
from rank_bm25 import BM25Okapi

from specproof.schemas import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[\.\-/][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase engineering-friendly tokenization preserving numbers, units, and standards."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25Okapi index over chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tokenized = [tokenize(c.text) or ["_empty_"] for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if chunks else None

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return list of (chunk_index, normalized_score) sorted descending."""
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        raw_scores = self._bm25.get_scores(q_tokens)
        max_s = float(max(raw_scores)) if len(raw_scores) else 0.0
        ranked = sorted(enumerate(raw_scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
        if max_s <= 0.0:
            return [(idx, 0.0) for idx, _ in ranked]
        return [(idx, float(score) / max_s) for idx, score in ranked]

