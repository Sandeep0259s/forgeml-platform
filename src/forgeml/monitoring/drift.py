"""Production inference logging and PSI / Kolmogorov-Smirnov drift monitoring (v2.4)."""

from __future__ import annotations

import json
import math
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

DriftStatus = Literal["insufficient_data", "healthy", "warning", "drifted"]


class FeatureDriftMetric(BaseModel):
    """Per-feature distribution drift statistics comparing live traffic to training reference."""

    feature: str
    kind: Literal["numeric", "categorical"]
    psi: float
    ks_stat: float | None = None
    ks_pvalue: float | None = None
    tvd: float | None = None
    ref_mean: float | None = None
    live_mean: float | None = None
    drifted: bool = False


class DriftReport(BaseModel):
    """Aggregated drift & SLA monitoring summary for a deployed model_id."""

    model_id: str
    status: DriftStatus
    retrain_recommended: bool
    n_live_samples: int
    max_psi: float = 0.0
    drifted_features: list[str] = Field(default_factory=list)
    ood_rate: float = 0.0
    live_latency_p50_ms: float | None = None
    live_latency_p99_ms: float | None = None
    prediction_summary: dict[str, Any] = Field(default_factory=dict)
    features: list[FeatureDriftMetric] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    generated_at: str


def build_reference_profile(
    train_df: pd.DataFrame,
    *,
    exclude_columns: set[str] | None = None,
    max_sample_values: int = 500,
) -> dict[str, Any]:
    """Capture compact training-distribution statistics for PSI and KS drift monitoring."""
    excluded = set(exclude_columns or set())
    numeric_profiles: dict[str, Any] = {}
    categorical_profiles: dict[str, Any] = {}

    for col in train_df.columns:
        if col in excluded:
            continue
        series = train_df[col].dropna()
        if series.empty:
            continue

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            arr = series.to_numpy(dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size < 2:
                continue
            quantiles = np.linspace(0.0, 1.0, 11)
            edges = np.unique(np.quantile(arr, quantiles))
            if edges.size < 2:
                edges = np.array([float(arr.min()) - 1e-6, float(arr.max()) + 1e-6])
            counts, _ = np.histogram(arr, bins=edges)
            probs = (counts / max(float(arr.size), 1.0)).tolist()

            # Compact sorted reference subsample for exact KS two-sample test
            if arr.size > max_sample_values:
                idx = np.linspace(0, arr.size - 1, max_sample_values, dtype=int)
                ref_sample = np.sort(arr)[idx].tolist()
            else:
                ref_sample = np.sort(arr).tolist()

            numeric_profiles[str(col)] = {
                "bin_edges": [round(float(x), 6) for x in edges.tolist()],
                "bin_probs": [round(float(p), 6) for p in probs],
                "mean": round(float(np.mean(arr)), 6),
                "std": round(float(np.std(arr)), 6),
                "min": round(float(np.min(arr)), 6),
                "max": round(float(np.max(arr)), 6),
                "sample": [round(float(v), 6) for v in ref_sample],
            }
        else:
            vc = series.astype(str).value_counts(normalize=True).head(30)
            categorical_profiles[str(col)] = {
                "probs": {str(k): round(float(v), 6) for k, v in vc.items()},
                "n_unique": int(series.astype(str).nunique()),
            }

    return {
        "schema_version": "1.0",
        "n_reference_rows": int(len(train_df)),
        "numeric": numeric_profiles,
        "categorical": categorical_profiles,
    }


def _compute_psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), eps, 1.0)
    a = np.clip(np.asarray(actual, dtype=float), eps, 1.0)
    e = e / e.sum()
    a = a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _ks_two_sample(ref_sorted: np.ndarray, live_vals: np.ndarray) -> tuple[float, float]:
    """Compute 2-sample KS statistic and p-value (uses scipy if installed, else exact ECDF)."""
    try:
        from scipy.stats import ks_2samp

        res = ks_2samp(ref_sorted, live_vals)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        a = np.sort(np.asarray(ref_sorted, dtype=float))
        b = np.sort(np.asarray(live_vals, dtype=float))
        n1, n2 = len(a), len(b)
        if n1 == 0 or n2 == 0:
            return 0.0, 1.0
        combined = np.concatenate([a, b])
        cdf1 = np.searchsorted(a, combined, side="right") / n1
        cdf2 = np.searchsorted(b, combined, side="right") / n2
        d_stat = float(np.max(np.abs(cdf1 - cdf2)))
        en = math.sqrt((n1 * n2) / (n1 + n2))
        lam = (en + 0.12 + 0.11 / max(en, 1e-9)) * d_stat
        # Asymptotic Kolmogorov survival approximation
        pval = 2.0 * sum(
            ((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2)) for k in range(1, 8)
        )
        pval = float(max(0.0, min(1.0, pval)))
        return d_stat, pval


class InferenceLogger:
    """Thread-safe append-only JSONL inference logger for live drift monitoring."""

    def __init__(self, monitoring_dir: str | Path) -> None:
        self.monitoring_dir = Path(monitoring_dir)
        self._lock = threading.Lock()

    def log_path(self, model_id: str) -> Path:
        return self.monitoring_dir / model_id / "predictions.jsonl"

    def log_prediction(
        self,
        *,
        model_id: str,
        model_version: str,
        features: dict[str, Any],
        prediction: Any,
        confidence: float | None = None,
        ood_score: float | None = None,
        latency_ms: float | None = None,
    ) -> None:
        path = self.log_path(model_id)
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "model_version": model_version,
            "features": features,
            "prediction": prediction,
            "confidence": confidence,
            "ood_score": ood_score,
            "latency_ms": round(float(latency_ms), 4) if latency_ms is not None else None,
        }
        line = json.dumps(record, default=str) + "\n"
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def read_recent(self, model_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        path = self.log_path(model_id)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for ln in lines[-limit:]:
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out


def compute_drift_report(
    *,
    prod_dir: str | Path,
    monitoring_dir: str | Path,
    model_id: str,
    window_size: int = 1000,
    min_samples: int = 10,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ood_alert_rate: float = 0.20,
) -> DriftReport:
    """Compute feature PSI/KS drift, OOD rate, and live latency metrics for a deployed model."""
    now = datetime.now(UTC).isoformat()
    ref_path = Path(prod_dir) / model_id / "reference_stats.json"
    logger = InferenceLogger(monitoring_dir)
    records = logger.read_recent(model_id, limit=window_size)

    if len(records) < min_samples:
        return DriftReport(
            model_id=model_id,
            status="insufficient_data",
            retrain_recommended=False,
            n_live_samples=len(records),
            reasons=[
                f"Need at least {min_samples} live predictions to compute drift "
                f"(currently {len(records)})."
            ],
            generated_at=now,
        )

    ref_profile: dict[str, Any] = {}
    if ref_path.exists():
        ref_profile = json.loads(ref_path.read_text(encoding="utf-8"))

    # Live latencies & OOD rate
    latencies = [float(r["latency_ms"]) for r in records if r.get("latency_ms") is not None]
    p50_ms = round(float(np.percentile(latencies, 50)), 3) if latencies else None
    p99_ms = round(float(np.percentile(latencies, 99)), 3) if latencies else None

    ood_vals = [float(r["ood_score"]) for r in records if r.get("ood_score") is not None]
    ood_rate = round(float(np.mean([v > 0.5 for v in ood_vals])), 4) if ood_vals else 0.0

    # Prediction summary
    preds = [r.get("prediction") for r in records if r.get("prediction") is not None]
    pred_summary: dict[str, Any] = {"count": len(preds)}
    if preds and all(isinstance(p, (int, float)) and not isinstance(p, bool) for p in preds):
        p_arr = np.asarray(preds, dtype=float)
        pred_summary.update(
            {
                "mean": round(float(np.mean(p_arr)), 5),
                "std": round(float(np.std(p_arr)), 5),
                "min": round(float(np.min(p_arr)), 5),
                "max": round(float(np.max(p_arr)), 5),
            }
        )
    elif preds:
        vc = pd.Series([str(p) for p in preds]).value_counts(normalize=True).head(10)
        pred_summary["top_classes"] = {str(k): round(float(v), 4) for k, v in vc.items()}

    live_rows = [r.get("features") or {} for r in records]
    live_df = pd.DataFrame(live_rows)

    feature_metrics: list[FeatureDriftMetric] = []
    drifted_features: list[str] = []
    max_psi = 0.0

    # Numeric feature drift (PSI + KS)
    for col, spec in (ref_profile.get("numeric") or {}).items():
        if col not in live_df.columns:
            continue
        vals = pd.to_numeric(live_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size < 3:
            continue

        edges = np.asarray(spec["bin_edges"], dtype=float)
        ref_probs = np.asarray(spec["bin_probs"], dtype=float)
        if edges.size >= 2:
            # Extend outer bin edges to capture out-of-range live observations cleanly
            ext_edges = edges.copy()
            ext_edges[0] = min(ext_edges[0], float(vals.min()) - 1e-6)
            ext_edges[-1] = max(ext_edges[-1], float(vals.max()) + 1e-6)
            live_counts, _ = np.histogram(vals, bins=ext_edges)
            live_probs = live_counts / max(float(vals.size), 1.0)
            psi = _compute_psi(ref_probs, live_probs)
        else:
            psi = 0.0

        ref_sample = np.asarray(spec.get("sample") or [], dtype=float)
        ks_stat, ks_pval = _ks_two_sample(ref_sample, vals) if ref_sample.size else (None, None)
        is_drifted = psi >= psi_alert or (
            ks_stat is not None and ks_pval is not None and ks_stat >= 0.30 and ks_pval < 0.01
        )
        max_psi = max(max_psi, psi)
        if is_drifted:
            drifted_features.append(col)

        feature_metrics.append(
            FeatureDriftMetric(
                feature=col,
                kind="numeric",
                psi=round(psi, 5),
                ks_stat=round(ks_stat, 5) if ks_stat is not None else None,
                ks_pvalue=round(ks_pval, 6) if ks_pval is not None else None,
                ref_mean=spec.get("mean"),
                live_mean=round(float(np.mean(vals)), 6),
                drifted=is_drifted,
            )
        )

    # Categorical feature drift (PSI + TVD)
    for col, spec in (ref_profile.get("categorical") or {}).items():
        if col not in live_df.columns:
            continue
        vals = live_df[col].dropna().astype(str)
        if vals.empty:
            continue
        ref_map: dict[str, float] = dict(spec.get("probs") or {})
        live_vc = vals.value_counts(normalize=True).to_dict()
        keys = sorted(set(ref_map.keys()) | set(live_vc.keys()))
        ref_vec = np.asarray([ref_map.get(k, 0.0) for k in keys], dtype=float)
        live_vec = np.asarray([float(live_vc.get(k, 0.0)) for k in keys], dtype=float)
        psi = _compute_psi(ref_vec, live_vec)
        tvd = float(0.5 * np.sum(np.abs(ref_vec - live_vec)))
        is_drifted = psi >= psi_alert or tvd >= 0.35
        max_psi = max(max_psi, psi)
        if is_drifted:
            drifted_features.append(col)
        feature_metrics.append(
            FeatureDriftMetric(
                feature=col,
                kind="categorical",
                psi=round(psi, 5),
                tvd=round(tvd, 5),
                drifted=is_drifted,
            )
        )

    feature_metrics.sort(key=lambda m: m.psi, reverse=True)

    reasons: list[str] = []
    if drifted_features:
        reasons.append(
            f"{len(drifted_features)} feature(s) exceeded drift thresholds: "
            + ", ".join(drifted_features[:5])
        )
    if ood_rate >= ood_alert_rate:
        reasons.append(f"Live OOD rate {ood_rate:.1%} exceeded threshold {ood_alert_rate:.1%}.")

    if drifted_features or ood_rate >= ood_alert_rate or max_psi >= psi_alert:
        overall_status: DriftStatus = "drifted"
        retrain = True
    elif max_psi >= psi_warn:
        overall_status = "warning"
        retrain = False
        reasons.append(f"Moderate distribution shift detected (max PSI={max_psi:.3f}).")
    else:
        overall_status = "healthy"
        retrain = False
        reasons.append(f"All monitored features within healthy PSI bounds (max PSI={max_psi:.3f}).")

    return DriftReport(
        model_id=model_id,
        status=overall_status,
        retrain_recommended=retrain,
        n_live_samples=len(records),
        max_psi=round(max_psi, 5),
        drifted_features=drifted_features,
        ood_rate=ood_rate,
        live_latency_p50_ms=p50_ms,
        live_latency_p99_ms=p99_ms,
        prediction_summary=pred_summary,
        features=feature_metrics,
        reasons=reasons,
        generated_at=now,
    )
