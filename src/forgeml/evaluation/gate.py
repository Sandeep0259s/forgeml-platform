"""Candidate vs. baseline promotion gatekeeper with prod/<model_id> lookup (Iteration 4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forgeml.config import RunConfig
from forgeml.evaluation.evaluator import EvaluationReport


class GateDecision(BaseModel):
    """Result of comparing a candidate run against the current baseline."""

    passed: bool
    metric: str
    candidate_score: float
    baseline_score: float | None
    baseline_run_id: str | None = None
    delta: float
    higher_is_better: bool = True
    min_improvement: float = 0.0
    metric_deltas: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    reason: str


def load_baseline_summary(
    prod_dir: str | Path,
    model_id: str,
) -> dict[str, Any] | None:
    """Load the currently promoted baseline eval_summary.json for model_id, if present."""
    summary_path = Path(prod_dir) / model_id / "eval_summary.json"
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text(encoding="utf-8"))


def evaluate_gate(
    *,
    metric: str,
    candidate_score: float,
    baseline_score: float | None,
    min_improvement: float = 0.0,
    higher_is_better: bool = True,
    baseline_run_id: str | None = None,
    metric_deltas: dict[str, dict[str, float | None]] | None = None,
) -> GateDecision:
    """Decide whether a candidate model improves sufficiently over the baseline."""
    if baseline_score is None:
        return GateDecision(
            passed=True,
            metric=metric,
            candidate_score=candidate_score,
            baseline_score=None,
            baseline_run_id=None,
            delta=0.0,
            higher_is_better=higher_is_better,
            min_improvement=min_improvement,
            metric_deltas=metric_deltas or {},
            reason="No existing baseline; candidate accepted as initial baseline.",
        )

    delta = (
        candidate_score - baseline_score if higher_is_better else baseline_score - candidate_score
    )
    passed = delta >= min_improvement
    reason = (
        f"Candidate improved {metric} by {delta:+.4f} (>= {min_improvement:.4f})."
        if passed
        else f"Candidate {metric} delta {delta:+.4f} below required {min_improvement:.4f}."
    )
    return GateDecision(
        passed=passed,
        metric=metric,
        candidate_score=candidate_score,
        baseline_score=baseline_score,
        baseline_run_id=baseline_run_id,
        delta=round(delta, 6),
        higher_is_better=higher_is_better,
        min_improvement=min_improvement,
        metric_deltas=metric_deltas or {},
        reason=reason,
    )


def run_promotion_gate(
    *,
    config: RunConfig,
    candidate_report: EvaluationReport,
    prod_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> GateDecision:
    """Compare candidate EvaluationReport against prod/<model_id> baseline and save eval_diff."""
    effective_prod = Path(prod_dir) if prod_dir is not None else Path(config.export.prod_dir)
    baseline = load_baseline_summary(effective_prod, config.model_id)

    baseline_score: float | None = None
    baseline_run_id: str | None = None
    metric_deltas: dict[str, dict[str, float | None]] = {}

    if baseline is not None:
        baseline_run_id = baseline.get("run_id")
        base_metrics = baseline.get("metrics") or {}
        metric_name = candidate_report.primary_metric
        if baseline.get("primary_metric") == metric_name and "primary_score" in baseline:
            baseline_score = float(baseline["primary_score"])
        elif metric_name in base_metrics:
            baseline_score = float(base_metrics[metric_name])

        all_metric_keys = sorted(set(candidate_report.metrics.keys()) | set(base_metrics.keys()))
        for key in all_metric_keys:
            cand_val = candidate_report.metrics.get(key)
            base_val = float(base_metrics[key]) if key in base_metrics else None
            diff_val = (
                round(cand_val - base_val, 6)
                if cand_val is not None and base_val is not None
                else None
            )
            metric_deltas[key] = {
                "candidate": cand_val,
                "baseline": base_val,
                "raw_diff": diff_val,
            }
    else:
        for key, cand_val in candidate_report.metrics.items():
            metric_deltas[key] = {"candidate": cand_val, "baseline": None, "raw_diff": None}

    decision = evaluate_gate(
        metric=candidate_report.primary_metric,
        candidate_score=candidate_report.primary_score,
        baseline_score=baseline_score,
        min_improvement=config.evaluation.min_improvement,
        higher_is_better=config.evaluation.higher_is_better,
        baseline_run_id=baseline_run_id,
        metric_deltas=metric_deltas,
    )

    # Worst-slice guardrail: block promotion if any subgroup falls below min_slice_score
    min_slice = config.evaluation.min_slice_score
    worst = candidate_report.worst_slice
    if decision.passed and min_slice is not None and worst is not None:
        w_score = float(worst["score"])
        violated = (
            w_score < min_slice if config.evaluation.higher_is_better else w_score > min_slice
        )
        if violated:
            decision = decision.model_copy(
                update={
                    "passed": False,
                    "reason": (
                        f"Worst-slice gate failed on {worst['column']}='{worst['value']}' "
                        f"(n={worst['count']}): {worst['metric']}={w_score:.4f} violates "
                        f"min_slice_score={min_slice:.4f}."
                    ),
                }
            )

    # p99 inference latency SLA guardrail (v2.4)
    max_p99 = config.evaluation.max_p99_latency_ms
    lat_info = candidate_report.latency_ms
    if decision.passed and max_p99 is not None and lat_info is not None and "p99_ms" in lat_info:
        p99_val = float(lat_info["p99_ms"])
        if p99_val > max_p99:
            decision = decision.model_copy(
                update={
                    "passed": False,
                    "reason": (
                        f"Latency SLA gate failed: single-row p99={p99_val:.3f}ms "
                        f"exceeds max_p99_latency_ms={max_p99:.3f}ms."
                    ),
                }
            )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "eval_diff.json").write_text(
            decision.model_dump_json(indent=2),
            encoding="utf-8",
        )

    return decision
