"""Evaluation runner for SpecProof vs Plain-LLM and Naive-RAG baselines."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from rapidfuzz import fuzz

from eval.baselines import run_naive_rag_baseline, run_plain_llm_baseline
from eval.metrics import CLASSES, compute_compliance_metrics, compute_leveling_metrics
from specproof.compliance.pipeline import run_compliance
from specproof.config import REPO_ROOT
from specproof.leveling.pipeline import run_leveling
from specproof.llm.client import LLMClient, MockLLMHandler
from specproof.schemas import ComplianceOptions, ProjectContext
from specproof.telemetry import RunTracer


def _match_condition_result(query: str, report_conditions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Match an evaluated ConditionResult to a labeled ground-truth query by text similarity."""
    best = None
    best_score = -1.0
    q_low = query.lower()
    for c in report_conditions:
        txt = (c.get("text") or "").lower()
        score = fuzz.token_set_ratio(q_low, txt)
        if score > best_score:
            best_score = score
            best = c
    return best


def _plot_charts(
    split: str,
    out_dir: Path,
    comparison: dict[str, dict[str, Any]],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Accuracy & Trust bar chart (separated exact_correct vs unsafe_wrong vs citation validity)
    systems = list(comparison.keys())
    acc_vals = [comparison[s].get("exact_correct_rate", 0.0) for s in systems]
    ans_acc_vals = [comparison[s].get("answered_exact_accuracy", 0.0) for s in systems]
    cit_vals = [comparison[s].get("citation_validity_rate", 0.0) for s in systems]

    x = np.arange(len(systems))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w, acc_vals, width=w, label="Exact Correct Rate", color="#2563eb")
    ax.bar(x, ans_acc_vals, width=w, label="Answered Exact Rate", color="#16a34a")
    ax.bar(x + w, cit_vals, width=w, label="Citation Validity", color="#0891b2")
    ax.set_xticks(x)
    ax.set_xticklabels(systems)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"SpecProof vs Baselines ({split} split)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    bar_path = out_dir / f"{split}_accuracy_bar.png"
    fig.tight_layout()
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)
    paths["accuracy_bar"] = bar_path

    # 2. Risk-coverage curve for SpecProof
    sp = comparison.get("SpecProof", {})
    curve = sp.get("risk_coverage_curve", [])
    if curve:
        covs = [pt["coverage"] for pt in curve]
        risks = [pt["risk"] for pt in curve]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(covs, risks, marker="o", linewidth=2, color="#dc2626", label="Error Risk on Answered")
        ax.set_xlabel("Coverage (1 - Abstention Rate)")
        ax.set_ylabel("Error Rate on Answered Subset")
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, max(0.5, max(risks) + 0.05))
        ax.set_title(f"SpecProof Risk-Coverage Curve ({split} split)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        rc_path = out_dir / f"{split}_risk_coverage.png"
        fig.tight_layout()
        fig.savefig(rc_path, dpi=150)
        plt.close(fig)
        paths["risk_coverage"] = rc_path

    # 3. Confusion matrix for SpecProof
    cm = sp.get("confusion_matrix")
    if cm:
        mat = np.array([[cm[r][c] for c in CLASSES] for r in CLASSES], dtype=float)
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=25, ha="right")
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Expected")
        ax.set_title(f"SpecProof Confusion Matrix ({split} split)")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, int(mat[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        cm_path = out_dir / f"{split}_confusion_matrix.png"
        fig.tight_layout()
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        paths["confusion_matrix"] = cm_path

    return paths


def _build_generic_mock_llm(tracer: RunTracer) -> LLMClient:
    """Generic rule-free mock handler for offline CI smoke runs (no case-specific answers)."""
    def responder(prompt_name: str, variables: dict, msgs: list[dict[str, str]]) -> str:
        if prompt_name == "requirement_decomposition":
            text = str(variables.get("text", ""))
            mandatory = any(w in text.lower() for w in ("shall", "must", "provide", "submit"))
            kind = "numeric" if any(u in text for u in ("kV", "kA", "A ", "months")) else "text"
            return json.dumps(
                {
                    "conditions": [
                        {
                            "text": text,
                            "kind": kind,
                            "mandatory": mandatory,
                            "attribute": None,
                            "operator": ">=" if kind == "numeric" else "present",
                            "required_value": None,
                            "required_unit": None,
                            "source_span": text[:150],
                        }
                    ]
                }
            )
        if prompt_name == "judge":
            return json.dumps(
                {
                    "status": "needs_human_review",
                    "supporting_chunk_ids": [],
                    "quote": "",
                    "reasoning": "Offline mock smoke mode.",
                    "self_confidence": 0.5,
                    "review_reason": "other",
                }
            )
        if prompt_name == "entailment":
            return json.dumps({"relation": "neutral", "rationale": "Mock smoke."})
        if prompt_name == "scope_classification":
            return json.dumps({"state": "not_stated", "quote": None, "note": "Mock smoke.", "self_confidence": 0.5})
        if prompt_name == "bid_extraction":
            return json.dumps({})
        if prompt_name == "rationale_phrasing":
            return json.dumps({"reasons": ["Mock smoke run."]})
        return "{}"

    return LLMClient(tracer=tracer, provider_names=["mock"], mock_handler=MockLLMHandler(responder))


def _load_eval_cases(split: str) -> dict[str, Any]:
    """Load `<split>_cases.yaml`, or adapt `<split>_template.yaml` keeping only labelled entries."""
    cases_path = REPO_ROOT / "eval" / "cases" / f"{split}_cases.yaml"
    if cases_path.exists():
        return yaml.safe_load(cases_path.read_text(encoding="utf-8"))

    tmpl_path = REPO_ROOT / "eval" / "cases" / f"{split}_template.yaml"
    if not tmpl_path.exists():
        raise FileNotFoundError(f"Eval cases file not found: {cases_path}")

    tmpl = yaml.safe_load(tmpl_path.read_text(encoding="utf-8"))
    labelled_conditions: list[dict[str, Any]] = []
    for cond in tmpl.get("conditions", []):
        exp_status = cond.get("expected_status")
        if exp_status is None:
            continue
        labelled_conditions.append(
            {
                "id": cond["condition_id"],
                "query": cond["condition_text"],
                "expected_status": exp_status,
                "acceptable_statuses": cond.get("acceptable_statuses", []),
                "label_source": cond.get("label_source") or "assisted_human_verified",
                "expected_pages": cond.get("expected_pages", []),
            }
        )

    return {
        "split": split,
        "total_requirements": tmpl.get("total_requirements", 30),
        "compliance_cases": [
            {
                "case_id": split,
                "spec_file": tmpl["spec_file"],
                "supplier_file": tmpl["supplier_file"],
                "conditions": labelled_conditions,
            }
        ],
        "leveling_cases": [],
    }


def execute_eval(
    split: str = "test",
    out_dir: Path | None = None,
    include_baselines: bool = True,
    use_mock: bool = False,
    pin_provider: str | None = None,
) -> dict[str, Any]:
    """Run evaluation on `dev`, `test`, `test_real`, or `stress` split and save metrics + charts."""
    data = _load_eval_cases(split)

    out = out_dir or (REPO_ROOT / "eval" / "results")
    out.mkdir(parents=True, exist_ok=True)

    tracer = RunTracer(run_id=f"eval_{split}")
    if use_mock:
        llm = _build_generic_mock_llm(tracer)
    elif pin_provider:
        llm = LLMClient(tracer=tracer, pin_provider=pin_provider, allow_failover=False)
    else:
        llm = LLMClient(tracer=tracer)

    sp_preds: list[dict[str, Any]] = []
    plain_preds: list[dict[str, Any]] = []
    rag_preds: list[dict[str, Any]] = []

    for case in data.get("compliance_cases", []):
        spec_p = REPO_ROOT / case["spec_file"]
        sup_p = REPO_ROOT / case["supplier_file"]
        report = run_compliance(
            spec_p,
            sup_p,
            options=ComplianceOptions(max_requirements=30),
            llm=llm,
            tracer=tracer,
            allow_transformer=not use_mock,
        )
        flat_conds = [
            c.model_dump()
            for r in report.requirements
            for c in r.conditions
        ]
        for cond in case.get("conditions", []):
            matched = _match_condition_result(cond["query"], flat_conds)
            if matched:
                cites = matched.get("supplier_citations", [])
                sp_preds.append(
                    {
                        "id": cond["id"],
                        "expected_status": cond["expected_status"],
                        "acceptable_statuses": cond.get("acceptable_statuses", []),
                        "label_source": cond.get("label_source", "pre_run"),
                        "predicted_status": matched["status"],
                        "confidence": matched["confidence"],
                        "total_citations": len(cites),
                        "verified_citations": sum(1 for c in cites if c.get("verified")),
                        "cited_pages": [c["page"] for c in cites],
                        "expected_pages": cond.get("expected_pages", []),
                        "review_reasons": matched.get("review_reasons", []),
                    }
                )
            else:
                sp_preds.append(
                    {
                        "id": cond["id"],
                        "expected_status": cond["expected_status"],
                        "acceptable_statuses": cond.get("acceptable_statuses", []),
                        "label_source": cond.get("label_source", "pre_run"),
                        "predicted_status": "missing",
                        "confidence": 0.5,
                        "total_citations": 0,
                        "verified_citations": 0,
                        "cited_pages": [],
                        "expected_pages": cond.get("expected_pages", []),
                        "review_reasons": [],
                    }
                )

        if include_baselines:
            plain_preds.extend(run_plain_llm_baseline(spec_p, sup_p, case.get("conditions", []), llm))
            rag_preds.extend(run_naive_rag_baseline(spec_p, sup_p, case.get("conditions", []), llm))

    comparison: dict[str, dict[str, Any]] = {
        "SpecProof": compute_compliance_metrics(sp_preds),
    }
    headline_preds = [p for p in sp_preds if p.get("label_source") != "post_hoc"]
    if headline_preds:
        majority_label = Counter(p["expected_status"] for p in headline_preds).most_common(1)[0][0]
        majority_preds = [
            {
                **p,
                "predicted_status": majority_label,
                "confidence": 1.0,
                "total_citations": 0,
                "verified_citations": 0,
                "cited_pages": [],
                "review_reasons": [],
            }
            for p in sp_preds
        ]
        comparison["Majority-Class"] = compute_compliance_metrics(majority_preds)
    if include_baselines and plain_preds:
        comparison["Plain-LLM"] = compute_compliance_metrics(plain_preds)
    if include_baselines and rag_preds:
        comparison["Naive-RAG"] = compute_compliance_metrics(rag_preds)

    # Leveling evaluation
    lvl_eval_rows: list[dict[str, Any]] = []
    for lcase in data.get("leveling_cases", []):
        spec_p = REPO_ROOT / lcase["spec_file"]
        bid_ps = [REPO_ROOT / bf for bf in lcase["bid_files"]]
        ctx = ProjectContext(
            need_by_date=lcase["need_by_date"],
            assumed_award_date=lcase.get("assumed_award_date"),
        )
        lvl_rep = run_leveling(
            spec_p,
            bid_ps,
            project_context=ctx,
            compliance_options=ComplianceOptions(max_requirements=25),
            llm=llm,
            tracer=tracer,
            allow_transformer=not use_mock,
        )
        cell_map = {(c.scope_item_id, c.bid_id): c.state.value for c in lvl_rep.scope_matrix}
        scope_checks = []
        for b_id, expected_items in lcase.get("expected_scope", {}).items():
            for item_id, exp_state in expected_items.items():
                scope_checks.append(
                    {"bid": b_id, "item": item_id, "expected": exp_state, "predicted": cell_map.get((item_id, b_id), "not_stated")}
                )
        sched_map = {s.bid_id: s.risk for s in lvl_rep.schedule}
        sched_checks = [
            {"bid": b_id, "expected": exp_r, "predicted": sched_map.get(b_id, "unknown")}
            for b_id, exp_r in lcase.get("expected_schedule_risk", {}).items()
        ]
        lvl_eval_rows.append(
            {
                "case_id": lcase["case_id"],
                "decision_match": lvl_rep.recommendation.decision == lcase.get("expected_decision"),
                "scope_checks": scope_checks,
                "schedule_checks": sched_checks,
            }
        )

    leveling_metrics = compute_leveling_metrics(lvl_eval_rows)
    chart_paths = _plot_charts(split, out, comparison)

    # Write CSV & JSON
    csv_path = out / f"{split}_comparison.csv"
    per_class_headers = [
        col
        for c in CLASSES
        for col in (f"{c}_precision", f"{c}_recall")
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "count", "exact_correct", "exact_correct_rate", "acceptable_abstain", "unsafe_wrong", "abstain_rate", "macro_f1", "citation_validity_rate", "hallucinated_evidence_rate", "brier_score", "ece", *per_class_headers])
        for sys_name, m in comparison.items():
            per_cls = m.get("per_class", {})
            per_cls_vals = [
                val
                for c in CLASSES
                for val in (
                    per_cls.get(c, {}).get("precision", 0.0),
                    per_cls.get(c, {}).get("recall", 0.0),
                )
            ]
            w.writerow(
                [
                    sys_name,
                    m.get("count"),
                    m.get("exact_correct"),
                    m.get("exact_correct_rate"),
                    m.get("acceptable_abstain"),
                    m.get("unsafe_wrong"),
                    m.get("abstain_rate"),
                    m.get("macro_f1"),
                    m.get("citation_validity_rate"),
                    m.get("hallucinated_evidence_rate"),
                    m.get("brier_score"),
                    m.get("ece"),
                    *per_cls_vals,
                ]
            )

    provider_error_count = sum(
        1 for p in sp_preds if "provider_error" in p.get("review_reasons", [])
    )
    summary_payload = {
        "split": split,
        "mock_offline_smoke": use_mock,
        "pinned_provider": pin_provider,
        "failover_enabled": False if pin_provider else True,
        "provider_error_count": provider_error_count,
        "compliance": comparison,
        "leveling": leveling_metrics,
        "operational": tracer.cost_latency_summary(),
        "models": tracer.model_info_summary(),
        "charts": {k: str(v) for k, v in chart_paths.items()},
    }
    json_path = out / f"{split}_metrics.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    for sys_name, m in comparison.items():
        per_cls = m.get("per_class", {})
        cls_summary = ", ".join(
            f"{c}(P={per_cls.get(c, {}).get('precision', 0.0):.2f}, R={per_cls.get(c, {}).get('recall', 0.0):.2f})"
            for c in CLASSES
        )
        print(f"[{sys_name}] exact={m.get('exact_correct_rate')} | {cls_summary}")
    print(f"Saved evaluation results to {json_path} and {csv_path}")
    return summary_payload


if __name__ == "__main__":
    execute_eval(split="test", use_mock=True)

