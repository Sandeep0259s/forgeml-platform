"""Tests for ForgeML v2.2: Costs, Calibration, Thresholds, Slices/OOD, Anomaly, Clustering & LTR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.datasets import make_blobs, make_classification

from forgeml.config import (
    CostMatrixConfig,
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
)
from forgeml.serving.app import create_app
from forgeml.tournament import TournamentRequest, run_auto_tournament
from forgeml.trainers.base import DataBundle
from forgeml.trainers.registry import create_trainer
from forgeml.trainers.tabular_trainer import compute_tabular_metrics
from pipelines.train_promote_flow import train_promote_flow


def test_asymmetric_metrics_calibration_threshold_and_ood_serving(tmp_path: Path) -> None:
    X, y = make_classification(
        n_samples=320,
        n_features=6,
        n_informative=4,
        weights=[0.85, 0.15],
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["region"] = np.where(np.arange(len(df)) % 2 == 0, "north", "south")
    df["target"] = y.astype(int)
    csv_path = tmp_path / "imbalanced_med.csv"
    df.to_csv(csv_path, index=False)

    # Verify SMAPE & RMSLE regression metrics directly
    reg_m = compute_tabular_metrics(
        y_true=np.array([10.0, 20.0, 30.0]),
        y_pred=np.array([11.0, 19.0, 33.0]),
        y_proba=None,
        task_type="regression",
        n_classes=None,
    )
    assert "smape" in reg_m and 0 < reg_m["smape"] < 15.0
    assert "rmsle" in reg_m and reg_m["rmsle"] < 0.2

    cfg = RunConfig(
        run_id="med_f2_v1",
        model_id="med_screen",
        adapter="random_forest",
        task_type="classification",
        dataset=DatasetConfig(
            path=str(csv_path),
            target_column="target",
            split_strategy="stratified_kfold",
            test_size=0.2,
            n_splits=3,
        ),
        hyperparameters={"n_estimators": 60, "max_depth": 6},
        evaluation=EvaluationConfig(
            primary_metric="f2",
            higher_is_better=True,
            calibration="sigmoid",
            optimize_threshold=True,
            cost_matrix=CostMatrixConfig(fp_cost=1.0, fn_cost=15.0),
            slice_columns=["region"],
            ood_detection=True,
        ),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_name="test-med-f2",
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
    assert (
        tmp_path / "eval" / "med_screen" / "med_f2_v1" / "plots" / "slice_performance.png"
    ).exists()

    # Check live serving returns OOD score + triggers warning on extreme outlier & unseen category
    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)

    normal_rec = df.drop(columns=["target"]).iloc[0].to_dict()
    resp_ok = client.post("/predict/med_screen", json=normal_rec)
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["ood_score"] is not None
    assert body_ok["ood_warnings"] == []

    ood_rec = dict(normal_rec)
    ood_rec["f0"] = 999.0
    ood_rec["region"] = "antarctica"
    resp_ood = client.post("/predict/med_screen", json=ood_rec)
    assert resp_ood.status_code == 200
    body_ood = resp_ood.json()
    assert body_ood["ood_score"] >= 0.8
    assert len(body_ood["ood_warnings"]) >= 2


def test_worst_slice_gate_blocks_unfair_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 200
    f0 = rng.normal(0, 1, size=n)
    f1 = rng.normal(0, 1, size=n)
    region = np.array(["good_slice"] * 150 + ["bad_slice"] * 50)
    # Good slice follows f0 > 0 cleanly; bad slice is pure random coin flip
    y = np.concatenate([(f0[:150] > 0).astype(int), rng.integers(0, 2, size=50)])
    csv_path = tmp_path / "slice_gate.csv"
    pd.DataFrame({"f0": f0, "f1": f1, "region": region, "target": y}).to_csv(csv_path, index=False)

    cfg = RunConfig(
        run_id="slice_fail_v1",
        model_id="slice_guarded",
        adapter="linear",
        task_type="classification",
        dataset=DatasetConfig(path=str(csv_path), target_column="target", test_size=0.25),
        evaluation=EvaluationConfig(
            primary_metric="f1_macro",
            slice_columns=["region"],
            min_slice_score=0.90,  # bad_slice will violate this!
        ),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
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
    assert out["promoted"] is False
    assert out["status"] == "rejected_by_gate"
    assert "Worst-slice gate failed" in out["stages"][2]["reason"]


def test_unsupervised_anomaly_detection_and_clustering_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    normal = rng.normal(0, 1, size=(180, 4))
    outliers = rng.normal(8.0, 0.5, size=(12, 4))
    X_anom = np.vstack([normal, outliers])
    y_anom = np.array([0] * 180 + [1] * 12)
    df_anom = pd.DataFrame(X_anom, columns=[f"s{i}" for i in range(4)])
    df_anom["is_anomaly"] = y_anom
    anom_csv = tmp_path / "anomalies.csv"
    df_anom.to_csv(anom_csv, index=False)

    # Test all 4 anomaly adapters (including PyTorch/SVD autoencoder!)
    for adapter in ("isolation_forest", "lof", "one_class_svm", "autoencoder"):
        cfg_a = RunConfig(
            run_id=f"anom_{adapter}",
            model_id=f"anom_{adapter}",
            adapter=adapter,
            task_type="anomaly_detection",
            dataset=DatasetConfig(
                path=str(anom_csv), target_column="is_anomaly", split_strategy="pre_split"
            ),
            hyperparameters={"contamination": 0.06} if adapter != "one_class_svm" else {"nu": 0.06},
            hardware=HardwareConfig(device="cpu"),
        )
        res_a = create_trainer(cfg_a).fit(DataBundle(splits={"train": df_anom, "val": df_anom}))
        assert res_a.metrics["roc_auc"] > 0.90

    # Purely UNLABELED anomaly pipeline + live serving (no target_column!)
    unlabeled_csv = tmp_path / "unlabeled_sensors.csv"
    df_anom.drop(columns=["is_anomaly"]).to_csv(unlabeled_csv, index=False)
    cfg_unlab = RunConfig(
        run_id="unlab_if_v1",
        model_id="sensor_anom",
        adapter="isolation_forest",
        task_type="anomaly_detection",
        dataset=DatasetConfig(path=str(unlabeled_csv), test_size=0.2),
        evaluation=EvaluationConfig(primary_metric="mean_anomaly_score", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    out_a = train_promote_flow(
        cfg_unlab,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert out_a["promoted"] is True
    assert (
        tmp_path
        / "eval"
        / "sensor_anom"
        / "unlab_if_v1"
        / "plots"
        / "anomaly_score_distribution.png"
    ).exists()

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    r_norm = client.post("/predict/sensor_anom", json={"s0": 0.1, "s1": -0.2, "s2": 0.0, "s3": 0.1})
    r_out = client.post("/predict/sensor_anom", json={"s0": 9.5, "s1": 8.2, "s2": 8.8, "s3": 9.1})
    assert r_norm.status_code == 200 and r_norm.json()["prediction"] == "normal"
    assert r_out.status_code == 200 and r_out.json()["prediction"] == "anomaly"

    # Unsupervised Clustering Auto-Tournament (kmeans, hdbscan, gmm) + promotion + serving
    Xc, _ = make_blobs(n_samples=180, centers=3, cluster_std=0.6, random_state=42)
    clust_csv = tmp_path / "blobs.csv"
    pd.DataFrame(Xc, columns=["x0", "x1"]).to_csv(clust_csv, index=False)

    summary_c = run_auto_tournament(
        TournamentRequest(
            dataset_path=str(clust_csv),
            model_id="customer_clusters",
            task_type="clustering",
            models=["kmeans", "hdbscan", "gmm"],
            depth="fast",
            split_schemes=["holdout_80_20"],
            promote_winner=True,
        ),
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        runs_config_dir=tmp_path / "runs",
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert summary_c.primary_metric == "silhouette_score"
    assert summary_c.completed_trials == 3
    assert summary_c.winner is not None and summary_c.winner.mean_score is not None
    assert summary_c.winner.mean_score > 0.6
    assert summary_c.promotion_result and summary_c.promotion_result["promoted"] is True

    r_cl = client.post(
        "/predict/customer_clusters", json={"x0": float(Xc[0, 0]), "x1": float(Xc[0, 1])}
    )
    assert r_cl.status_code == 200
    assert isinstance(r_cl.json()["prediction"], int)


def test_learning_to_rank_pipeline_tournament_and_serving(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rows = []
    for q in range(40):
        for _ in range(10):
            bm25 = rng.uniform(0, 10)
            click_rate = rng.uniform(0, 1)
            freshness = rng.uniform(0, 1)
            score = 0.6 * bm25 + 4.0 * click_rate + 1.5 * freshness + rng.normal(0, 0.5)
            rel = 3 if score > 7.5 else (2 if score > 5.5 else (1 if score > 3.5 else 0))
            rows.append(
                {
                    "query_id": f"q_{q:03d}",
                    "bm25": round(float(bm25), 3),
                    "click_rate": round(float(click_rate), 3),
                    "freshness": round(float(freshness), 3),
                    "relevance": rel,
                }
            )
    rank_csv = tmp_path / "search_ranking.csv"
    pd.DataFrame(rows).to_csv(rank_csv, index=False)

    # Include optional GBDT rankers when installed alongside always-available sklearn_ranker
    rank_models = ["sklearn_ranker"]
    for m, pkg in [
        ("xgb_ranker", "xgboost"),
        ("lgbm_ranker", "lightgbm"),
        ("catboost_ranker", "catboost"),
    ]:
        try:
            __import__(pkg)
            rank_models.append(m)
        except ImportError:
            pass

    summary = run_auto_tournament(
        TournamentRequest(
            dataset_path=str(rank_csv),
            model_id="search_ranker",
            task_type="learning_to_rank",
            target_column="relevance",
            group_column="query_id",
            models=rank_models,
            depth="fast",
            split_schemes=["cv_3fold", "holdout_70_30"],
            promote_winner=True,
        ),
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        runs_config_dir=tmp_path / "runs",
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert summary.primary_metric == "ndcg_at_10"
    assert summary.completed_trials == len(rank_models)
    assert summary.winner is not None and summary.winner.mean_score is not None
    assert summary.winner.mean_score > 0.85
    assert summary.promotion_result and summary.promotion_result["promoted"] is True

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    resp = client.post(
        "/predict/search_ranker",
        json={"bm25": 9.2, "click_rate": 0.85, "freshness": 0.9},
    )
    assert resp.status_code == 200
    assert isinstance(resp.json()["prediction"], float)
