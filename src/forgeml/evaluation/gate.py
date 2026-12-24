"""Candidate vs. baseline promotion gatekeeper (expanded in Iteration 4)."""

from __future__ import annotations

from pydantic import BaseModel


class GateDecision(BaseModel):
    """Result of comparing a candidate run against the current baseline."""

    passed: bool
    metric: str
    candidate_score: float
    baseline_score: float | None
    delta: float
    reason: str


def evaluate_gate(
    *,
    metric: str,
    candidate_score: float,
    baseline_score: float | None,
    min_improvement: float = 0.0,
    higher_is_better: bool = True,
) -> GateDecision:
    """Decide whether a candidate model improves sufficiently over the baseline."""
    if baseline_score is None:
        return GateDecision(
            passed=True,
            metric=metric,
            candidate_score=candidate_score,
            baseline_score=None,
            delta=0.0,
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
        delta=delta,
        reason=reason,
    )
