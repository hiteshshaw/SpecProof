"""Evidence-based confidence calibration, abstention thresholding, and risk-coverage fitting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from specproof.config import get_settings
from specproof.schemas import ConditionResult, ReviewReason, Status


def load_calibration_config(path: Optional[Path] = None) -> dict[str, Any]:
    """Load calibration weights and abstention threshold from config/calibration.json."""
    cfg_path = path or get_settings().calibration_path
    if not cfg_path.exists():
        return {
            "version": "1.0",
            "mode": "rule_based_initial",
            "abstain_threshold": get_settings().abstain_threshold,
            "weights": {
                "citation_verified": 0.30,
                "match_ratio": 0.15,
                "numeric_agreement": 0.20,
                "retrieval_score": 0.10,
                "judge_self_confidence": 0.15,
                "verifier_agreement": 0.10,
            },
            "penalties": {
                "low_text_quality": 0.25,
                "numeric_conflict": 0.35,
                "unresolved_placeholder": 0.40,
                "citation_unverified": 0.45,
            },
        }
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def compute_calibrated_confidence(
    signals: dict[str, Any],
    status: Status,
    cal_cfg: Optional[dict[str, Any]] = None,
) -> float:
    """Compute calibrated confidence from verifiable evidence signals (never LLM self-score alone)."""
    cfg = cal_cfg or load_calibration_config()

    cit_ok = float(signals.get("citation_verified", 0) or 0)
    match_r = float(signals.get("match_ratio", 0.0) or 0.0)
    num_agree_raw = signals.get("numeric_agreement")
    num_agree = 1.0 if num_agree_raw == 1 else (0.0 if num_agree_raw == 0 else 0.7)
    ret_score = float(signals.get("retrieval_score", 0.0) or 0.0)
    ret_margin = float(signals.get("retrieval_margin", 0.0) or 0.0)
    judge_conf = float(signals.get("judge_self_confidence", 0.5) or 0.5)
    ver_raw = signals.get("verifier_agreement")
    ver_agree = 1.0 if ver_raw == 1 else (0.0 if ver_raw == 0 else 0.7)
    sc_raw = signals.get("self_consistency")
    sc_agree = 1.0 if sc_raw == 1 else (0.0 if sc_raw == 0 else 0.8)

    if cfg.get("mode") == "logistic_regression" and "coef" in cfg and "intercept" in cfg:
        feats = [
            cit_ok,
            match_r,
            num_agree,
            ret_score,
            ret_margin,
            judge_conf,
            ver_agree,
            sc_agree,
            float(signals.get("low_text_quality", 0) or 0),
        ]
        coef = cfg["coef"]
        z = float(cfg["intercept"]) + sum(float(w) * x for w, x in zip(coef, feats))
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
    else:
        w = cfg.get("weights", {})
        if status == Status.missing:
            # For missing: confidence is higher when retrieval score is low/clean and judge is confident nothing matches
            search_clean = max(0.0, 1.0 - max(0.0, ret_score - 0.55))
            prob = 0.45 * judge_conf + 0.35 * search_clean + 0.20 * sc_agree
        else:
            prob = (
                float(w.get("citation_verified", 0.30)) * cit_ok
                + float(w.get("match_ratio", 0.15)) * match_r
                + float(w.get("numeric_agreement", 0.20)) * num_agree
                + float(w.get("retrieval_score", 0.10)) * min(1.0, ret_score + 0.2)
                + float(w.get("judge_self_confidence", 0.15)) * judge_conf
                + float(w.get("verifier_agreement", 0.10)) * ver_agree
            )

    pen = cfg.get("penalties", {})
    if signals.get("low_text_quality"):
        prob -= float(pen.get("low_text_quality", 0.25))
    if signals.get("has_conflict"):
        prob -= float(pen.get("numeric_conflict", 0.35))
    if signals.get("unresolved_placeholder"):
        prob -= float(pen.get("unresolved_placeholder", 0.40))
    if status in (Status.complies, Status.deviates) and not cit_ok:
        prob -= float(pen.get("citation_unverified", 0.45))

    return round(max(0.01, min(0.99, prob)), 4)


def apply_abstention(
    cond: ConditionResult,
    threshold: float,
) -> ConditionResult:
    """Abstain to `needs_human_review` when calibrated confidence is below threshold."""
    if cond.status == Status.needs_human_review:
        return cond
    if cond.confidence < threshold:
        reasons = list(cond.review_reasons)
        if ReviewReason.low_confidence not in reasons:
            reasons.append(ReviewReason.low_confidence)
        return cond.model_copy(
            update={
                "status": Status.needs_human_review,
                "review_reasons": reasons,
                "reasoning": (
                    f"{cond.reasoning} [Abstained: calibrated confidence "
                    f"{cond.confidence:.2f} < threshold {threshold:.2f}.]"
                ),
            }
        )
    return cond


def select_abstention_threshold(
    confidences: list[float],
    correct_flags: list[int],
    target_error_rate: float = 0.05,
) -> tuple[float, list[dict[str, float]]]:
    """Choose minimum threshold achieving <= target_error_rate on answered subset + risk-coverage curve."""
    if not confidences:
        return 0.65, []

    thresholds = sorted({round(x, 2) for x in np.linspace(0.30, 0.95, 14)}.union({0.65}))
    curve: list[dict[str, float]] = []
    chosen = 0.85

    n = len(confidences)
    best_cov_within_target = -1.0

    for thr in thresholds:
        answered = [(c, y) for c, y in zip(confidences, correct_flags) if c >= thr]
        coverage = len(answered) / n
        if answered:
            err = 1.0 - (sum(y for _, y in answered) / len(answered))
        else:
            err = 0.0
        curve.append(
            {
                "threshold": thr,
                "coverage": round(coverage, 4),
                "accuracy": round(1.0 - err, 4) if answered else 1.0,
                "risk": round(err, 4),
            }
        )
        if answered and err <= target_error_rate and coverage > best_cov_within_target:
            best_cov_within_target = coverage
            chosen = thr

    return chosen, curve


def fit_calibration_model(
    dev_samples: list[dict[str, Any]],
    target_error_rate: float = 0.05,
    save_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Fit logistic regression calibration on dev samples if sufficient; else keep rule-based priors."""
    base_cfg = load_calibration_config(save_path)
    if len(dev_samples) < 12 or len({s["correct"] for s in dev_samples}) < 2:
        # Compute threshold on dev using rule-based scores
        confs = [compute_calibrated_confidence(s["signals"], Status(s["status"]), base_cfg) for s in dev_samples]
        ys = [int(s["correct"]) for s in dev_samples]
        thr, curve = select_abstention_threshold(confs, ys, target_error_rate=target_error_rate)
        base_cfg["abstain_threshold"] = thr if dev_samples else base_cfg.get("abstain_threshold", 0.65)
        base_cfg["dev_curve"] = curve
        base_cfg["notes"] = (
            f"Dev sample count ({len(dev_samples)}) below logistic-fit minimum or single-class; "
            "retained documented rule-based calibration."
        )
    else:
        X = []
        y = []
        for s in dev_samples:
            sig = s["signals"]
            X.append(
                [
                    float(sig.get("citation_verified", 0) or 0),
                    float(sig.get("match_ratio", 0.0) or 0.0),
                    float(1.0 if sig.get("numeric_agreement") == 1 else 0.7 if sig.get("numeric_agreement") is None else 0.0),
                    float(sig.get("retrieval_score", 0.0) or 0.0),
                    float(sig.get("retrieval_margin", 0.0) or 0.0),
                    float(sig.get("judge_self_confidence", 0.5) or 0.5),
                    float(1.0 if sig.get("verifier_agreement") == 1 else 0.7 if sig.get("verifier_agreement") is None else 0.0),
                    float(1.0 if sig.get("self_consistency") == 1 else 0.8 if sig.get("self_consistency") is None else 0.0),
                    float(sig.get("low_text_quality", 0) or 0),
                ]
            )
            y.append(int(s["correct"]))
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(np.array(X), np.array(y))
        probs = clf.predict_proba(np.array(X))[:, 1].tolist()
        thr, curve = select_abstention_threshold(probs, y, target_error_rate=target_error_rate)
        base_cfg["mode"] = "logistic_regression"
        base_cfg["coef"] = [round(float(c), 6) for c in clf.coef_[0]]
        base_cfg["intercept"] = round(float(clf.intercept_[0]), 6)
        base_cfg["abstain_threshold"] = thr
        base_cfg["dev_curve"] = curve
        base_cfg["notes"] = f"Logistic regression calibrated on {len(dev_samples)} dev samples."

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
    return base_cfg

