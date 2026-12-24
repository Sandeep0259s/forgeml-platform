"""Tests for ForgeML v2.4: Optuna HPO, Stacking Ensembles, p99 Latency Gate, Drift CT & Cloud."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from forgeml.cloud import pull_bundle_from_remote, sync_bundle_to_remote
from forgeml.config import (
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
)
from forgeml.monitoring.drift import compute_drift_report
from forgeml.serving.app import create_app
from forgeml.tournament import TournamentRequest, run_auto_tournament
from pipelines.train_promote_flow import train_promote_flow


def _make_classification_csv(path: Path, n: int = 220, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(5.0, 2.0, size=n)
    x3 = rng.uniform(-3.0, 3.0, size=n)
    cat = rng.choice(["us", "eu", "in"], size=n)
    logits = 1.8 * x1 - 0.6 * (x2 - 5.0) + 0.9 * x3 + (cat == "in").astype(float) * 0.7
    y = (logits + rng.normal(0, 0.5, size=n) > 0.2).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "region": cat, "target": y})
    df.to_csv(path, index=False)
    return path


def test_optuna_hpo_and_stacking_ensemble_in_tournament(tmp_path: Path) -> None:
    csv_path = _make_classification_csv(tmp_path / "cls.csv", n=220)
    req = TournamentRequest(
        dataset_path=str(csv_path),
        model_id="hpo_stack_demo",
        task_type="classification",
        target_column="target",
        models=["linear", "random_forest", "extra_trees"],
        depth="fast",
        split_schemes=["holdout_80_20"],
        hpo_trials=3,
        hpo_top_k=1,
        enable_stacking=True,
        stacking_top_k=2,
        stacking_mode="stacking",
        promote_winner=True,
    )
    summary = run_auto_tournament(
        req,
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        runs_config_dir=tmp_path / "runs",
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=tmp_path / "prod",
    )
    assert summary.winner is not None
    assert summary.winner.mean_score is not None and summary.winner.mean_score > 0.75
    trial_ids = [t.trial_id for t in summary.leaderboard]
    assert any("__hpo_" in tid for tid in trial_ids), f"Expected HPO trial in {trial_ids}"
    assert any(tid.startswith("stacking_ensemble__") for tid in trial_ids), (
        f"Expected stacking ensemble trial in {trial_ids}"
    )
    assert summary.promotion_result is not None
    assert summary.promotion_result["promoted"] is True
    assert (tmp_path / "prod" / "hpo_stack_demo" / "reference_stats.json").exists()


def test_direct_stacking_ensemble_and_p99_latency_gate(tmp_path: Path) -> None:
    csv_path = _make_classification_csv(tmp_path / "cls_lat.csv", n=180)
    db = f"sqlite:///{tmp_path / 'mlflow.db'}"
    roots = {
        "processed_root": tmp_path / "processed",
        "artifact_root": tmp_path / "models",
        "eval_root": tmp_path / "eval",
        "bundle_root": tmp_path / "bundles",
        "prod_root": tmp_path / "prod",
    }

    # 1. Impossible latency SLA (0.0001 ms) MUST block promotion
    strict_cfg = RunConfig(
        run_id="stack_strict_sla",
        model_id="sla_model",
        adapter="stacking_ensemble",
        task_type="classification",
        dataset=DatasetConfig(path=str(csv_path), target_column="target", test_size=0.2),
        hyperparameters={
            "mode": "blend",
            "base_models": [
                {"adapter": "linear", "params": {"C": 1.0}},
                {"adapter": "random_forest", "params": {"n_estimators": 20}},
            ],
        },
        evaluation=EvaluationConfig(
            primary_metric="f1_macro",
            min_improvement=0.0,
            max_p99_latency_ms=0.0001,
        ),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(tracking_uri=db),
        hardware=HardwareConfig(device="cpu"),
    )
    blocked = train_promote_flow(strict_cfg, **roots)
    assert blocked["promoted"] is False
    assert "Latency SLA gate failed" in blocked["stages"][2]["reason"]

    # 2. Realistic latency SLA (5000 ms) passes & promotes stacking_ensemble
    ok_cfg = strict_cfg.model_copy(
        update={
            "run_id": "stack_ok_sla",
            "evaluation": strict_cfg.evaluation.model_copy(update={"max_p99_latency_ms": 5000.0}),
        }
    )
    promoted = train_promote_flow(ok_cfg, **roots)
    assert promoted["promoted"] is True
    assert (tmp_path / "prod" / "sla_model" / "model.joblib").exists()


def test_live_drift_monitoring_ct_retrain_and_cloud_portability(tmp_path: Path) -> None:
    csv_path = _make_classification_csv(tmp_path / "cls_drift.csv", n=180)
    db = f"sqlite:///{tmp_path / 'mlflow.db'}"
    prod_root = tmp_path / "prod"
    mon_root = tmp_path / "monitoring"

    cfg = RunConfig(
        run_id="drift_v1",
        model_id="drift_demo",
        adapter="linear",
        task_type="classification",
        dataset=DatasetConfig(path=str(csv_path), target_column="target", test_size=0.2),
        evaluation=EvaluationConfig(primary_metric="f1_macro", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(prod_root),
        ),
        mlflow=MLflowConfig(tracking_uri=db),
        hardware=HardwareConfig(device="cpu"),
    )
    out = train_promote_flow(
        cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=prod_root,
    )
    assert out["promoted"] is True

    # Save compiled YAML so CT retrain endpoint can locate it
    cfg_yaml = tmp_path / "drift_v1.yaml"
    import yaml

    cfg_yaml.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")

    # 1. API Key Protection (FORGEML_API_KEY)
    api = create_app(
        prod_dir=prod_root,
        tracking_uri=db,
        monitoring_dir=mon_root,
        api_key="secret-cloud-token",
    )
    client = TestClient(api)
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["auth_enabled"] is True
    assert client.get("/api/monitoring/drift_demo/drift").status_code == 401

    headers = {"Authorization": "Bearer secret-cloud-token"}

    # 2. Send 15 heavily shifted live predictions -> must detect drift!
    for i in range(15):
        resp = client.post(
            "/predict/drift_demo",
            headers=headers,
            json={"x1": 12.0 + i * 0.2, "x2": 35.0 + i * 0.5, "x3": 14.0, "region": "in"},
        )
        assert resp.status_code == 200

    drift_resp = client.get("/api/monitoring/drift_demo/drift", headers=headers)
    assert drift_resp.status_code == 200
    drift_data = drift_resp.json()
    assert drift_data["status"] == "drifted"
    assert drift_data["retrain_recommended"] is True
    assert drift_data["n_live_samples"] == 15
    assert drift_data["max_psi"] >= 0.25
    assert "x1" in drift_data["drifted_features"]

    # Also verify direct library call matches
    direct = compute_drift_report(
        prod_dir=prod_root, monitoring_dir=mon_root, model_id="drift_demo"
    )
    assert direct.status == "drifted"

    # 3. Trigger automated CT retrain via API
    ct_resp = client.post(
        "/api/monitoring/drift_demo/trigger-retrain",
        headers=headers,
        json={"config_path": str(cfg_yaml), "force": False},
    )
    assert ct_resp.status_code == 200
    ct_json = ct_resp.json()
    assert ct_json["triggered"] is True
    assert ct_json["job_id"]
    # Wait briefly for background CT job to settle cleanly
    for _ in range(30):
        j = client.get(f"/api/jobs/{ct_json['job_id']}", headers=headers).json()
        if j["status"] in {"promoted", "rejected_by_gate", "completed", "failed"}:
            break
        time.sleep(0.2)

    # 4. Cloud Bundle Push & Pull round-trip (via local mirror URI)
    mirror_uri = f"file://{tmp_path / 'cloud_bucket'}"
    push_res = sync_bundle_to_remote(
        local_prod_dir=prod_root, model_id="drift_demo", remote_uri=mirror_uri
    )
    assert push_res["files_synced"] >= 4

    pulled_prod = tmp_path / "prod_remote_node"
    pull_res = pull_bundle_from_remote(
        remote_uri=mirror_uri, model_id="drift_demo", local_prod_dir=pulled_prod
    )
    assert pull_res["files_synced"] == push_res["files_synced"]
    assert (pulled_prod / "drift_demo" / "model.joblib").exists()
    assert (pulled_prod / "drift_demo" / "reference_stats.json").exists()

    # 5. Docker & Cloud deployment manifests exist and expose port 5000
    assert Path("Dockerfile").exists()
    assert Path("Dockerfile.gpu").exists()
    assert Path("docker-compose.yml").exists()
    assert "EXPOSE 5000" in Path("Dockerfile").read_text(encoding="utf-8")
