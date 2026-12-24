"""Tests for ForgeML v2.1: Free-Text/Multilingual, Time-Series Causality & Out-of-Core Engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forgeml.config import (
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
)
from forgeml.data.clean import add_causal_time_features, get_dataset_row_count, load_dataframe
from forgeml.data.features import audit_features, build_feature_pipeline
from forgeml.data.validate import DataValidationError, validate_and_prepare_splits
from forgeml.serving.app import create_app
from forgeml.tournament import TournamentRequest, run_auto_tournament
from forgeml.wizard.profiler import profile_dataset
from pipelines.train_promote_flow import train_promote_flow


def test_native_free_text_and_multilingual_hybrid_pipeline(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    billing_phrases = [
        "invoice payment failed double charged credit card refund needed immediately",
        "facture paiement refusé remboursement carte bancaire urgent",
        "बिल भुगतान विफल रिफंड तुरंत चाहिए अकाउंट चार्ज",
        "subscription renewal billing error overcharged monthly statement",
    ]
    tech_phrases = [
        "application crashes on startup timeout error 502 server connection refused",
        "erreur serveur connexion impossible écran noir application bloquée",
        "एप्लिकेशन क्रैश हो गया सर्वर कनेक्शन त्रुटि लॉगिन समस्या",
        "database latency spike api gateway broken authentication token expired",
    ]

    rows = []
    for i in range(180):
        is_billing = i % 2 == 0
        idx = i // 2
        base = (
            billing_phrases[idx % len(billing_phrases)]
            if is_billing
            else tech_phrases[idx % len(tech_phrases)]
        )
        rows.append(
            {
                "ticket_text": f"{base} ref_case_{i}",
                "priority": rng.choice(["low", "medium", "high"]),
                "account_age_days": int(rng.integers(10, 900)),
                "category": "billing" if is_billing else "technical",
            }
        )
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "multilingual_tickets.csv"
    df.to_csv(csv_path, index=False)

    # 1. Profiler + Feature Audit auto-detects free-text column
    prof = profile_dataset(csv_path, target_column="category")
    assert "ticket_text" in prof.feature_audit.text_columns
    assert prof.has_issue("free_text_features")

    # 2. Zero-leakage pipeline routes ticket_text through TextColumnFeaturizer (not OneHot)
    pipe = build_feature_pipeline(
        adapter_name="linear",
        task_type="classification",
        cleaning=RunConfig(
            run_id="t",
            model_id="t",
            adapter="linear",
            dataset=DatasetConfig(path=str(csv_path), target_column="category"),
        ).cleaning,
        feature_engineering=FeatureEngineeringConfig(
            text_strategy="tfidf_char", text_svd_components=12
        ),
        feature_selection=RunConfig(
            run_id="t",
            model_id="t",
            adapter="linear",
            dataset=DatasetConfig(path=str(csv_path), target_column="category"),
        ).feature_selection,
    )
    Xt = pipe.fit_transform(df.drop(columns=["category"]), df["category"])
    assert pipe.named_steps["prep"].text_cols_ == ["ticket_text"]
    assert "ticket_text" not in pipe.named_steps["prep"].categorical_cols_
    assert Xt.shape[0] == 180

    # 3. Full 4-stage pipeline + serving on unseen French/Hindi free-text!
    cfg = RunConfig(
        run_id="tickets_v1",
        model_id="tickets_nlp",
        adapter="linear",
        task_type="classification",
        dataset=DatasetConfig(
            path=str(csv_path),
            target_column="category",
            split_strategy="train_val_test",
            test_size=0.2,
            val_size=0.15,
        ),
        feature_engineering=FeatureEngineeringConfig(text_strategy="auto", text_svd_components=12),
        evaluation=EvaluationConfig(primary_metric="f1_macro", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_name="test-tickets-nlp",
        ),
        hardware=HardwareConfig(device="cpu"),
    )
    out = train_promote_flow(
        cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert out["promoted"] is True
    assert out["stages"][2]["primary_score"] > 0.90

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    resp = client.post(
        "/predict/tickets_nlp",
        json={
            "ticket_text": "facture paiement carte bancaire remboursement urgent",
            "priority": "high",
            "account_age_days": 120,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["prediction"] == "billing"


def test_time_series_causality_lags_leakage_guard_and_tournament(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 200
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    y = np.zeros(n, dtype=float)
    y[0] = 50.0
    for t in range(1, n):
        seasonal = 8.0 * np.sin(2.0 * np.pi * (t % 7) / 7.0)
        y[t] = 0.72 * y[t - 1] + 15.0 + seasonal + rng.normal(0, 1.5)

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "promo": (np.arange(n) % 10 == 0).astype(int),
            "demand": np.round(y, 2),
        }
    )
    csv_path = tmp_path / "daily_demand.csv"
    df.to_csv(csv_path, index=False)

    # Audit detects datetime column
    audit = audit_features(df, exclude_columns={"demand"})
    assert "date" in audit.datetime_columns

    # Causal lag helper strictly uses past values (row t lag_1 == row t-1 demand)
    lagged = add_causal_time_features(
        df, time_column="date", target_column="demand", lags=[1, 7], rolling_windows=[3]
    )
    assert np.isnan(lagged.loc[0, "demand_lag_1"])
    assert lagged.loc[5, "demand_lag_1"] == df.loc[4, "demand"]
    assert lagged.loc[5, "demand_roll_mean_3"] == pytest.approx(df.loc[2:4, "demand"].mean())

    # Chronological time_series_split: max(train date) < min(test date) + expanding CV
    cfg = RunConfig(
        run_id="demand_ts_v1",
        model_id="demand_ts",
        adapter="linear",
        task_type="regression",
        dataset=DatasetConfig(
            path=str(csv_path),
            target_column="demand",
            time_column="date",
            split_strategy="time_series_split",
            test_size=0.2,
            n_splits=4,
        ),
        feature_engineering=FeatureEngineeringConfig(
            scaling="auto",
            extract_datetime=True,
            cyclical_datetime=True,
            time_lags=[1, 7],
            rolling_windows=[3, 7],
        ),
        evaluation=EvaluationConfig(
            primary_metric="rmse", higher_is_better=False, min_improvement=0.0
        ),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_name="test-demand-ts",
        ),
        hardware=HardwareConfig(device="cpu"),
    )
    splits, _ = validate_and_prepare_splits(cfg)
    assert splits["train"]["date"].max() < splits["test"]["date"].min()
    assert -1 in set(splits["train"]["cv_fold"])  # burn-in block for expanding CV

    out = train_promote_flow(
        cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert out["promoted"] is True
    assert out["stages"][2]["primary_score"] < 5.0  # strong causal forecast RMSE

    # Pre-split temporal leakage guardrail MUST fail when train has dates after test
    leak_dir = tmp_path / "ts_leak"
    leak_dir.mkdir()
    df.iloc[100:].to_csv(leak_dir / "train.csv", index=False)  # FUTURE in train!
    df.iloc[:100].to_csv(leak_dir / "test.csv", index=False)  # PAST in test!
    cfg_leak = RunConfig(
        run_id="ts_leak_check",
        model_id="ts_leak_check",
        adapter="linear",
        task_type="regression",
        dataset=DatasetConfig(
            path=str(leak_dir),
            target_column="demand",
            time_column="date",
            split_strategy="pre_split",
        ),
    )
    with pytest.raises(DataValidationError, match="Temporal leakage"):
        validate_and_prepare_splits(cfg_leak)

    # Temporal Auto-Tournament with time_series_cv + time_holdout_80_20
    summary = run_auto_tournament(
        TournamentRequest(
            dataset_path=str(csv_path),
            model_id="demand_tourney",
            task_type="regression",
            target_column="demand",
            time_column="date",
            models=["linear", "random_forest", "gradient_boosting"],
            depth="fast",
            split_schemes=["time_series_cv", "time_holdout_80_20"],
            feature_engineering=FeatureEngineeringConfig(time_lags=[1, 7], rolling_windows=[3]),
            promote_winner=False,
        ),
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        runs_config_dir=tmp_path / "runs",
    )
    assert summary.completed_trials == 3
    assert summary.winner is not None
    assert set(summary.winner.per_scheme_scores.keys()) == {"time_series_cv", "time_holdout_80_20"}


def test_out_of_core_loading_tsv_parquet_and_max_rows(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "ts": pd.date_range("2025-01-01", periods=300, freq="h").astype(str),
            "val": np.arange(300, dtype=float),
            "label": np.arange(300) % 2,
        }
    )
    tsv_path = tmp_path / "sample.tsv"
    pq_path = tmp_path / "sample.parquet"
    df.to_csv(tsv_path, sep="\t", index=False)
    df.to_parquet(pq_path, index=False)

    assert get_dataset_row_count(tsv_path) == 300
    assert get_dataset_row_count(pq_path) == 300

    sampled_tsv = load_dataframe(tsv_path, max_rows=40)
    assert len(sampled_tsv) == 40

    # Chronological max_rows preserves the most recent tail ordered ascending
    tail_pq = load_dataframe(pq_path, max_rows=50, time_column="ts")
    assert len(tail_pq) == 50
    assert float(tail_pq["val"].iloc[-1]) == 299.0
    assert float(tail_pq["val"].iloc[0]) == 250.0
