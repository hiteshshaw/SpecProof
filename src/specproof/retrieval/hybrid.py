"""Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion and configurable variants."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

from specproof.config import get_settings
from specproof.numeric.ontology import expand_query_terms
from specproof.retrieval.bm25 import BM25Index
from specproof.retrieval.embed import DenseIndex
from specproof.schemas import Chunk

_QUERY_STOPWORDS = {
    "the", "shall", "must", "should", "may", "be", "of", "on", "a", "an", "for",
    "with", "and", "or", "to", "in", "is", "are", "as", "by", "at", "from", "all",
    "have", "has", "provide", "provided", "not", "less", "than", "minimum", "least",
}


@dataclass
class RetrievalResult:
    """Retrieved chunks plus calibrated retrieval-strength signals."""

    chunks: list[Chunk]
    scores: list[float]
    top_score: float
    margin: float
    query_used: str
    dense_backend: str


def build_multi_queries(
    query: str,
    attribute_hint: Optional[str] = None,
    required_value: Optional[str] = None,
    required_unit: Optional[str] = None,
) -> list[str]:
    """Build condition, attribute/value, and key-term queries for multi-query RRF."""
    synonyms = expand_query_terms(query, attribute_hint)
    q1 = f"{query} {' '.join(synonyms)}".strip() if synonyms else query
    queries = [q1]

    # Query 2: attribute / numeric target focus
    attr_parts = []
    if attribute_hint:
        attr_parts.append(attribute_hint.replace("_", " "))
    if required_value:
        attr_parts.append(str(required_value))
    if required_unit:
        attr_parts.append(str(required_unit))
    attr_parts.extend(synonyms[:4])
    q2 = " ".join(p for p in attr_parts if p).strip()
    if q2 and q2.lower() != q1.lower():
        queries.append(q2)

    # Query 3: stripped key-term / noun-phrase tokens (removes boilerplate modal words)
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\.\-/]*", query)
    key_tokens = [t for t in tokens if t.lower() not in _QUERY_STOPWORDS and len(t) >= 2]
    q3 = " ".join(key_tokens).strip()
    if q3 and q3.lower() not in {x.lower() for x in queries}:
        queries.append(q3)

    return queries


class HybridRetriever:
    """RRF fusion of BM25 lexical search and optional dense vector similarity."""

    def __init__(
        self,
        chunks: list[Chunk],
        embed_model: Optional[str] = None,
        allow_transformer: bool = True,
        use_dense: Optional[bool] = None,
    ) -> None:
        settings = get_settings()
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.dense: Optional[DenseIndex] = None
        self.dense_backend = "disabled (BM25-only)"
        self.warning: Optional[str] = None

        dense_enabled = settings.use_dense if use_dense is None else use_dense
        if dense_enabled:
            try:
                self.dense = DenseIndex(
                    chunks,
                    model_name=embed_model or settings.embed_model,
                    allow_transformer=allow_transformer,
                )
                self.dense_backend = self.dense.backend
                self.warning = self.dense.warning
            except Exception as exc:
                self.dense = None
                self.dense_backend = "bm25-fallback"
                self.warning = (
                    f"Dense embedding index failed to initialize ({type(exc).__name__}: {exc}); "
                    "fell back to BM25-only retrieval."
                )

    def search(
        self,
        query: str,
        attribute_hint: Optional[str] = None,
        is_numeric: bool = False,
        top_k: int = 5,
        retrieval_mode: Literal["A_top5", "B_top8", "C_multiquery_top8"] = "A_top5",
        required_value: Optional[str] = None,
        required_unit: Optional[str] = None,
    ) -> RetrievalResult:
        """Retrieve top-k chunks according to retrieval_mode (A_top5 default)."""
        if not self.chunks:
            return RetrievalResult(
                chunks=[],
                scores=[],
                top_score=0.0,
                margin=0.0,
                query_used=query,
                dense_backend=self.dense_backend,
            )

        if retrieval_mode == "B_top8":
            eff_k = 8
            max_per_page = None
            queries = [
                f"{query} {' '.join(expand_query_terms(query, attribute_hint))}".strip()
                if expand_query_terms(query, attribute_hint)
                else query
            ]
        elif retrieval_mode == "C_multiquery_top8":
            eff_k = 8
            max_per_page = 3
            queries = build_multi_queries(
                query,
                attribute_hint=attribute_hint,
                required_value=required_value,
                required_unit=required_unit,
            )
        else:
            eff_k = top_k
            max_per_page = None
            syns = expand_query_terms(query, attribute_hint)
            queries = [f"{query} {' '.join(syns)}".strip() if syns else query]

        pool_k = min(len(self.chunks), max(eff_k * 3, 18))
        rrf_k = 60.0
        n_rank_lists = len(queries) * (2 if self.dense is not None else 1)
        max_possible_rrf = max(1, n_rank_lists) / (rrf_k + 1.0)

        fused: dict[int, float] = {}
        best_raw: dict[int, float] = {}

        for q in queries:
            bm25_hits = self.bm25.search(q, top_k=pool_k)
            dense_hits = self.dense.search(q, top_k=pool_k) if self.dense is not None else []
            for rank, (idx, score) in enumerate(bm25_hits, start=1):
                if score > 0:
                    fused[idx] = fused.get(idx, 0.0) + (1.0 / (rrf_k + rank))
                    best_raw[idx] = max(best_raw.get(idx, 0.0), score)
            for rank, (idx, score) in enumerate(dense_hits, start=1):
                if score > 0:
                    fused[idx] = fused.get(idx, 0.0) + (1.0 / (rrf_k + rank))
                    best_raw[idx] = max(best_raw.get(idx, 0.0), score)

        if not fused:
            for idx in range(min(eff_k, len(self.chunks))):
                fused[idx] = 0.0

        scored: list[tuple[int, float]] = []
        for idx, rrf_val in fused.items():
            rrf_norm = min(1.0, rrf_val / max_possible_rrf)
            raw_best = best_raw.get(idx, 0.0)
            combined = 0.6 * rrf_norm + 0.4 * raw_best
            scored.append((idx, round(combined, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)

        if max_per_page is not None:
            selected: list[tuple[int, float]] = []
            page_counts: dict[int, int] = {}
            for idx, sc in scored:
                pg = self.chunks[idx].page
                if page_counts.get(pg, 0) >= max_per_page:
                    continue
                selected.append((idx, sc))
                page_counts[pg] = page_counts.get(pg, 0) + 1
                if len(selected) >= eff_k:
                    break
        else:
            selected = scored[:eff_k]

        if is_numeric:
            table_candidates = [(idx, sc) for idx, sc in scored if self.chunks[idx].is_table]
            if not table_candidates:
                table_candidates = [(i, 0.01) for i, ch in enumerate(self.chunks) if ch.is_table]
            if table_candidates and not any(self.chunks[idx].is_table for idx, _ in selected):
                best_tbl = table_candidates[0]
                if len(selected) >= eff_k and selected:
                    selected[-1] = best_tbl
                else:
                    selected.append(best_tbl)

        top_score = selected[0][1] if selected else 0.0
        second_score = selected[1][1] if len(selected) > 1 else 0.0
        margin = round(max(0.0, top_score - second_score), 4)

        return RetrievalResult(
            chunks=[self.chunks[idx] for idx, _ in selected],
            scores=[sc for _, sc in selected],
            top_score=top_score,
            margin=margin,
            query_used=" || ".join(queries),
            dense_backend=self.dense_backend,
        )
