"""Evaluation metrics: exact_correct, acceptable_abstain, unsafe_wrong, abstention, ECE/Brier."""

from __future__ import annotations

from typing import Any

import numpy as np

CLASSES = ["complies", "deviates", "missing", "needs_human_review"]


def _compute_subset_metrics(
    predictions: list[dict[str, Any]],
    abstain_threshold: float = 0.65,
) -> dict[str, Any]:
    """Compute separated trust and accuracy metrics for a prediction subset."""
    n = len(predictions)
    if n == 0:
        return {"count": 0}

    y_true = [p["expected_status"] for p in predictions]
    y_pred = [p["predicted_status"] for p in predictions]
    confs = [float(p.get("confidence", 0.5)) for p in predictions]

    # Separated outcome buckets (never merged into one combined accuracy score)
    exact_correct_count = 0
    acceptable_abstain_count = 0
    unsafe_wrong_count = 0
    unsafe_wrong_examples: list[dict[str, Any]] = []
    abstain_count = 0

    for p in predictions:
        exp = p["expected_status"]
        pred = p["predicted_status"]
        acc_list = set(p.get("acceptable_statuses") or [])
        conf = float(p.get("confidence", 0.5))

        if pred == "needs_human_review":
            abstain_count += 1

        if pred == exp:
            exact_correct_count += 1
        elif pred == "needs_human_review" and "needs_human_review" in acc_list:
            acceptable_abstain_count += 1
        elif pred != "needs_human_review" and pred not in acc_list and conf >= abstain_threshold:
            unsafe_wrong_count += 1
            unsafe_wrong_examples.append(
                {
                    "id": p.get("id"),
                    "expected": exp,
                    "predicted": pred,
                    "confidence": conf,
                }
            )

    # Per-class precision, recall, F1, and confusion matrix
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    confusion: dict[str, dict[str, int]] = {c: {c2: 0 for c2 in CLASSES} for c in CLASSES}
    for t, p in zip(y_true, y_pred):
        if t in confusion and p in confusion[t]:
            confusion[t][p] += 1

    for c in CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == c),
        }
        if per_class[c]["support"] > 0:
            f1s.append(f1)

    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    # Citation metrics
    total_cites = sum(int(p.get("total_citations", 0)) for p in predictions)
    verified_cites = sum(int(p.get("verified_citations", 0)) for p in predictions)
    hallucinated_cites = max(0, total_cites - verified_cites)
    citation_validity_rate = verified_cites / total_cites if total_cites > 0 else 1.0
    hallucinated_evidence_rate = hallucinated_cites / n

    page_checks = [p for p in predictions if p.get("expected_pages")]
    page_correct = sum(
        1
        for p in page_checks
        if any(pg in p["expected_pages"] for pg in p.get("cited_pages", []))
    )
    citation_page_correctness = page_correct / len(page_checks) if page_checks else 1.0

    answered = [p for p in predictions if p["predicted_status"] != "needs_human_review"]
    answered_exact_accuracy = (
        sum(1 for p in answered if p["predicted_status"] == p["expected_status"]) / len(answered)
        if answered
        else 1.0
    )

    # Brier score & 5-bin ECE (strict exact match correctness)
    correct_bin = [1.0 if t == p else 0.0 for t, p in zip(y_true, y_pred)]
    brier = float(np.mean([(c - y) ** 2 for c, y in zip(confs, correct_bin)]))

    ece = 0.0
    bins = np.linspace(0.0, 1.0, 6)
    for b_lo, b_hi in zip(bins[:-1], bins[1:]):
        idxs = [i for i, c in enumerate(confs) if (b_lo <= c < b_hi) or (b_hi == 1.0 and c == 1.0)]
        if idxs:
            avg_conf = sum(confs[i] for i in idxs) / len(idxs)
            avg_acc = sum(correct_bin[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_conf - avg_acc)

    # Risk-coverage curve across confidence thresholds
    risk_coverage: list[dict[str, float]] = []
    for thr in [round(x, 2) for x in np.linspace(0.30, 0.95, 14)]:
        subset = [p for p in predictions if float(p.get("confidence", 0.0)) >= thr]
        cov = len(subset) / n
        if subset:
            acc_s = sum(1 for p in subset if p["predicted_status"] == p["expected_status"]) / len(subset)
            risk_s = 1.0 - acc_s
        else:
            acc_s = 1.0
            risk_s = 0.0
        risk_coverage.append(
            {
                "threshold": thr,
                "coverage": round(cov, 4),
                "accuracy": round(acc_s, 4),
                "risk": round(risk_s, 4),
            }
        )

    return {
        "count": n,
        "exact_correct": exact_correct_count,
        "exact_correct_rate": round(exact_correct_count / n, 4),
        "acceptable_abstain": acceptable_abstain_count,
        "acceptable_abstain_rate": round(acceptable_abstain_count / n, 4),
        "unsafe_wrong": unsafe_wrong_count,
        "unsafe_wrong_rate": round(unsafe_wrong_count / n, 4),
        "unsafe_wrong_examples": unsafe_wrong_examples,
        "abstain_count": abstain_count,
        "abstain_rate": round(abstain_count / n, 4),
        "answered_exact_accuracy": round(answered_exact_accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "citation_validity_rate": round(citation_validity_rate, 4),
        "citation_page_correctness": round(citation_page_correctness, 4),
        "hallucinated_evidence_rate": round(hallucinated_evidence_rate, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "risk_coverage_curve": risk_coverage,
    }


def compute_compliance_metrics(
    predictions: list[dict[str, Any]],
    abstain_threshold: float = 0.65,
) -> dict[str, Any]:
    """Compute headline metrics excluding post_hoc labels; report post_hoc subset separately."""
    headline_preds = [p for p in predictions if p.get("label_source") != "post_hoc"]
    post_hoc_preds = [p for p in predictions if p.get("label_source") == "post_hoc"]

    metrics = _compute_subset_metrics(headline_preds, abstain_threshold=abstain_threshold)
    metrics["post_hoc_excluded_count"] = len(post_hoc_preds)
    if post_hoc_preds:
        metrics["post_hoc_separate"] = _compute_subset_metrics(
            post_hoc_preds, abstain_threshold=abstain_threshold
        )
    return metrics


def compute_leveling_metrics(leveling_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute scope-gap precision/recall, schedule exactness, and ranking agreement."""
    if not leveling_results:
        return {"count": 0}

    scope_total = 0
    scope_correct = 0
    gap_tp = gap_fp = gap_fn = 0
    sched_total = 0
    sched_correct = 0
    decision_matches = 0

    for res in leveling_results:
        if res.get("decision_match"):
            decision_matches += 1
        for sc in res.get("scope_checks", []):
            scope_total += 1
            exp = sc["expected"]
            pred = sc["predicted"]
            if exp == pred:
                scope_correct += 1
            exp_is_gap = exp in ("excluded", "not_stated")
            pred_is_gap = pred in ("excluded", "not_stated")
            if exp_is_gap and pred_is_gap:
                gap_tp += 1
            elif pred_is_gap and not exp_is_gap:
                gap_fp += 1
            elif exp_is_gap and not pred_is_gap:
                gap_fn += 1

        for sch in res.get("schedule_checks", []):
            sched_total += 1
            if sch["expected"] == sch["predicted"]:
                sched_correct += 1

    gap_prec = gap_tp / (gap_tp + gap_fp) if (gap_tp + gap_fp) > 0 else 1.0
    gap_rec = gap_tp / (gap_tp + gap_fn) if (gap_tp + gap_fn) > 0 else 1.0

    return {
        "scenarios": len(leveling_results),
        "decision_accuracy": round(decision_matches / len(leveling_results), 4),
        "scope_accuracy": round(scope_correct / scope_total, 4) if scope_total else 1.0,
        "scope_gap_precision": round(gap_prec, 4),
        "scope_gap_recall": round(gap_rec, 4),
        "schedule_risk_accuracy": round(sched_correct / sched_total, 4) if sched_total else 1.0,
    }
