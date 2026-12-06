"""Unit tests for separated evaluation metrics and post_hoc exclusion."""

from __future__ import annotations

from eval.metrics import compute_compliance_metrics
from eval.run_eval import _load_eval_cases


def test_metrics_separate_buckets_and_exclude_post_hoc() -> None:
    preds = [
        {
            "id": "p1",
            "expected_status": "complies",
            "acceptable_statuses": [],
            "label_source": "pre_run",
            "predicted_status": "complies",
            "confidence": 0.92,
            "total_citations": 1,
            "verified_citations": 1,
        },
        {
            "id": "p2",
            "expected_status": "missing",
            "acceptable_statuses": ["needs_human_review"],
            "label_source": "pre_run",
            "predicted_status": "needs_human_review",
            "confidence": 0.70,
            "total_citations": 1,
            "verified_citations": 1,
        },
        {
            "id": "p3",
            "expected_status": "deviates",
            "acceptable_statuses": [],
            "label_source": "pre_run",
            "predicted_status": "complies",
            "confidence": 0.88,
            "total_citations": 1,
            "verified_citations": 1,
        },
        {
            "id": "post1",
            "expected_status": "complies",
            "acceptable_statuses": [],
            "label_source": "post_hoc",
            "predicted_status": "complies",
            "confidence": 0.95,
            "total_citations": 1,
            "verified_citations": 1,
        },
    ]
    m = compute_compliance_metrics(preds, abstain_threshold=0.65)
    assert m["count"] == 3
    assert m["post_hoc_excluded_count"] == 1
    assert m["exact_correct"] == 1
    assert m["acceptable_abstain"] == 1
    assert m["unsafe_wrong"] == 1
    assert m["abstain_count"] == 1
    assert m["post_hoc_separate"]["count"] == 1
    assert m["post_hoc_separate"]["exact_correct"] == 1


def test_load_eval_cases_filters_unverified_test_real() -> None:
    data = _load_eval_cases("test_real")
    assert data["split"] == "test_real"
    cases = data["compliance_cases"]
    assert len(cases) == 1
    conds = cases[0]["conditions"]
    assert len(conds) == 41
    assert all(c["expected_status"] is not None for c in conds)
    unverified_ids = {"C-0017", "C-0019", "C-0020", "C-0021", "C-0043"}
    assert not (unverified_ids & {c["id"] for c in conds})


