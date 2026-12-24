"""Integration tests for the Prefect DAG (dry-run + live Stage 1 leakage failure)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from forgeml.config import RunConfig
from forgeml.data.validate import DataValidationError
from forgeml.evaluation.gate import evaluate_gate
from pipelines.train_promote_flow import train_promote_flow


def test_dry_run_dag_logs_to_local_mlflow(tmp_path: Path) -> None:
    db_path = tmp_path / "test_mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"

    cfg = RunConfig.model_validate(
        {
            "run_id": "dag_dry_run_001",
            "model_id": "dag_demo_model",
            "adapter": "xgboost_clf",
            "task_type": "classification",
            "dry_run": True,
            "seed": 7,
            "dataset": {"path": "data/raw/sample.csv", "target_column": "target"},
            "mlflow": {
                "tracking_uri": tracking_uri,
                "experiment_name": "forgeml-pytest-dry-run",
            },
        }
    )

    result = train_promote_flow(cfg)

    assert result["status"] == "dry_run_completed"
    assert result["model_id"] == "dag_demo_model"
    assert len(result["stages"]) == 4
    assert all(stage["status"] == "dry_run_ok" for stage in result["stages"])

    client = MlflowClient(tracking_uri=tracking_uri)
    mlflow_run = client.get_run(result["mlflow_run_id"])
    assert mlflow_run.data.params["run_id"] == "dag_dry_run_001"
    assert mlflow_run.data.params["model_id"] == "dag_demo_model"
    assert mlflow_run.data.params["adapter"] == "xgboost_clf"
    assert mlflow_run.data.params["dry_run"] == "True"
    assert mlflow_run.data.metrics["dry_run_stages_completed"] == 4.0
    assert mlflow_run.data.tags["forgeml.status"] == "dry_run_completed"

    artifacts = client.list_artifacts(result["mlflow_run_id"], path="config")
    assert any(a.path.endswith("dag_dry_run_001.yaml") for a in artifacts)


def test_live_stage_1_fails_cleanly_on_train_val_duplicate(tmp_path: Path) -> None:
    split_dir = tmp_path / "leaked_dataset"
    split_dir.mkdir()
    pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]}).to_csv(
        split_dir / "train.csv", index=False
    )
    # Deliberate duplicate row (x=2.0, y=1) leaked into validation split
    pd.DataFrame({"x": [2.0, 5.0], "y": [1, 0]}).to_csv(split_dir / "val.csv", index=False)

    db_path = tmp_path / "leak_mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    cfg = RunConfig.model_validate(
        {
            "run_id": "leak_check_001",
            "model_id": "leak_demo",
            "adapter": "xgboost_clf",
            "task_type": "classification",
            "dry_run": False,
            "dataset": {
                "path": str(split_dir),
                "target_column": "y",
                "split_strategy": "pre_split",
            },
            "mlflow": {
                "tracking_uri": tracking_uri,
                "experiment_name": "forgeml-pytest-leakage",
            },
        }
    )

    with pytest.raises(DataValidationError, match="Duplicate sample leakage"):
        train_promote_flow(cfg, processed_root=tmp_path / "processed")

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("forgeml-pytest-leakage")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.tags["forgeml.status"] == "failed_stage_1_validation"


def test_gate_helper_accepts_and_rejects() -> None:
    initial = evaluate_gate(
        metric="f1_macro",
        candidate_score=0.80,
        baseline_score=None,
        min_improvement=0.01,
    )
    assert initial.passed is True

    rejected = evaluate_gate(
        metric="f1_macro",
        candidate_score=0.79,
        baseline_score=0.80,
        min_improvement=0.01,
    )
    assert rejected.passed is False

    accepted = evaluate_gate(
        metric="f1_macro",
        candidate_score=0.83,
        baseline_score=0.80,
        min_improvement=0.01,
    )
    assert accepted.passed is True
