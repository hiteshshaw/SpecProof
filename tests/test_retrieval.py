"""Unit tests for hybrid BM25 + dense retrieval and numeric table boosting."""

from __future__ import annotations

from specproof.retrieval.hybrid import HybridRetriever
from specproof.schemas import Chunk


def test_hybrid_retrieval_ranks_relevant_chunk_and_includes_table() -> None:
    chunks = [
        Chunk(
            chunk_id="d:1:0",
            doc_id="d",
            doc_name="submittal.pdf",
            page=1,
            text="General warranty terms: Equipment carries a standard 12 month warranty from shipment.",
            raw_text="General warranty terms: Equipment carries a standard 12 month warranty from shipment.",
        ),
        Chunk(
            chunk_id="d:2:0",
            doc_id="d",
            doc_name="submittal.pdf",
            page=2,
            text="Enclosure is NEMA 1 indoor steel painted ANSI 61 light gray.",
            raw_text="Enclosure is NEMA 1 indoor steel painted ANSI 61 light gray.",
        ),
        Chunk(
            chunk_id="d:3:0",
            doc_id="d",
            doc_name="submittal.pdf",
            page=3,
            is_table=True,
            text="| Parameter | Value | | Rated Continuous Current | 2000 A | | BIL | 95 kV |",
            raw_text="| Parameter | Value |\n| --- | --- |\n| Rated Continuous Current | 2000 A |\n| BIL | 95 kV |",
        ),
    ]
    retriever = HybridRetriever(chunks, allow_transformer=False)
    res = retriever.search(
        "Main busbar continuous current shall be at least 2000 A.",
        attribute_hint="continuous_current",
        is_numeric=True,
        top_k=2,
    )
    assert len(res.chunks) == 2
    assert any(c.is_table for c in res.chunks)
    assert res.chunks[0].chunk_id == "d:3:0"
    assert res.top_score > 0


def test_bm25_only_and_dense_fallback(monkeypatch) -> None:
    chunks = [
        Chunk(
            chunk_id="d:1:0",
            doc_id="d",
            doc_name="sub.pdf",
            page=1,
            text="Short-circuit interrupting rating is 65 kA.",
            raw_text="Short-circuit interrupting rating is 65 kA.",
        )
    ]
    bm25_only = HybridRetriever(chunks, use_dense=False)
    assert bm25_only.dense is None
    assert "BM25-only" in bm25_only.dense_backend
    r1 = bm25_only.search("short-circuit 65 kA", top_k=1)
    assert len(r1.chunks) == 1

    # Simulate sentence-transformers / torch import failure -> graceful BM25 fallback with warning
    def fail_dense(*args, **kwargs):
        raise ImportError("simulated torch failure")

    monkeypatch.setattr("specproof.retrieval.hybrid.DenseIndex", fail_dense)
    fb = HybridRetriever(chunks, use_dense=True)
    assert fb.dense is None
    assert fb.dense_backend == "bm25-fallback"
    assert fb.warning is not None and "simulated torch failure" in fb.warning


def test_multiquery_and_per_page_cap() -> None:
    chunks = [
        Chunk(
            chunk_id=f"d:1:{i}",
            doc_id="d",
            doc_name="sub.pdf",
            page=1,
            text=f"Ground bus item {i} on page 1 continuous rating 600 A.",
            raw_text=f"Ground bus item {i} on page 1 continuous rating 600 A.",
        )
        for i in range(5)
    ] + [
        Chunk(
            chunk_id="d:2:0",
            doc_id="d",
            doc_name="sub.pdf",
            page=2,
            text="Ground bus extends entire length of switchgear on page 2.",
            raw_text="Ground bus extends entire length of switchgear on page 2.",
        )
    ]
    ret = HybridRetriever(chunks, allow_transformer=False)
    res = ret.search(
        "The ground bus shall extend the entire length of the switchgear",
        attribute_hint="ground_bus",
        retrieval_mode="C_multiquery_top8",
    )
    page1_count = sum(1 for c in res.chunks if c.page == 1)
    assert page1_count <= 3
    assert any(c.page == 2 for c in res.chunks)



