"""Unit tests for the ForgeML CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from typer.testing import CliRunner

from forgeml import __version__
from forgeml.cli import app
from forgeml.config import load_config

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_cli_validate_config() -> None:
    cfg_path = REPO_ROOT / "configs/runs/dry_run.yaml"
    result = runner.invoke(app, ["validate-config", "--config", str(cfg_path)])
    assert result.exit_code == 0
    assert "Valid config: run_id=dry_run_001 model_id=dry_run_model" in result.stdout


def test_cli_profile_and_wizard_compile_valid_yaml(tmp_path: Path) -> None:
    csv_path = tmp_path / "liver_labs.csv"
    df = pd.DataFrame(
        {
            "patient_id": [f"p{i // 2}" for i in range(40)],
            "alt": [20.0 + i for i in range(40)],
            "ast": [18.0 + (i % 7) for i in range(40)],
            "label": [i % 2 for i in range(40)],
        }
    )
    # Add an intentional duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(csv_path, index=False)

    prof_res = runner.invoke(app, ["profile", str(csv_path), "--target", "label"])
    assert prof_res.exit_code == 0, prof_res.output
    assert "missing_splits" in prof_res.stdout
    assert "duplicate_rows" in prof_res.stdout
    assert "small_cohort" in prof_res.stdout

    out_dir = tmp_path / "compiled_runs"
    wiz_res = runner.invoke(
        app,
        [
            "wizard",
            "--dataset",
            str(csv_path),
            "--adapter",
            "xgboost_clf",
            "--target",
            "label",
            "--model-id",
            "liver_labs",
            "--run-id",
            "liver_run_001",
            "--output-dir",
            str(out_dir),
            "--yes",
        ],
    )
    assert wiz_res.exit_code == 0, wiz_res.output
    compiled_file = out_dir / "liver_run_001.yaml"
    assert compiled_file.exists()

    cfg = load_config(compiled_file)
    assert cfg.model_id == "liver_labs"
    assert cfg.run_id == "liver_run_001"
    assert cfg.dataset.split_strategy == "group_kfold"
    assert cfg.dataset.group_column == "patient_id"
    assert cfg.cleaning.drop_duplicates is True


def test_cli_run_dry_run_logs_to_mlflow(tmp_path: Path) -> None:
    db_path = tmp_path / "mlflow.db"
    cfg_path = tmp_path / "cli_dry_run.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "cli_smoke_001",
                "model_id": "cli_demo_model",
                "adapter": "xgboost_clf",
                "dry_run": False,
                "dataset": {"path": "data/raw/sample.csv", "target_column": "target"},
                "mlflow": {
                    "tracking_uri": f"sqlite:///{db_path}",
                    "experiment_name": "cli-smoke-test",
                },
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["run", "--config", str(cfg_path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "status=dry_run_completed" in result.stdout
    assert "model_id=cli_demo_model" in result.stdout
    assert db_path.exists()
