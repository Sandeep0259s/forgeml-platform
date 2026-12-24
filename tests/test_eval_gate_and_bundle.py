"""Integration tests for Iteration 4: Evaluator, Baseline Gate, Bundle, and /prod Promotion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from typer.testing import CliRunner

from forgeml.cli import app
from forgeml.config import RunConfig
from pipelines.train_promote_flow import train_promote_flow


class _GoodTabularEstimator(BaseEstimator):
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._model = HistGradientBoostingClassifier(max_iter=20, random_state=seed)
        self._evals: dict[str, dict[str, list[float]]] = {}

    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: list[tuple[Any, Any]] | None = None,
        verbose: bool = False,
    ) -> _GoodTabularEstimator:
        self._model.fit(X, y)
        self.is_fitted_ = True
        self._evals = {
            "validation_0": {"logloss": [0.6, 0.35, 0.22]},
            "validation_1": {"logloss": [0.62, 0.38, 0.25]},
        }
        return self

    def evals_result(self) -> dict[str, dict[str, list[float]]]:
        return self._evals

    def predict(self, X: Any) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._model.predict_proba(X)


class _BadTabularEstimator(BaseEstimator):
    """Intentionally weak baseline-losing classifier predicting only majority class."""

    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: list[tuple[Any, Any]] | None = None,
        verbose: bool = False,
    ) -> _BadTabularEstimator:
        self._model = DummyClassifier(strategy="most_frequent")
        self._model.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._model.predict_proba(X)


def _make_qlora_backend(eval_loss: float) -> Any:
    def _backend(
        *,
        config: RunConfig,
        spec: Any,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]] | None,
        device: str,
    ) -> dict[str, Any]:
        return {
            "train_loss": max(eval_loss - 0.1, 0.1),
            "eval_loss": eval_loss,
            "peak_vram_mb": 3850.0,
            "log_history": [
                {"step": 1, "loss": eval_loss + 0.3, "eval_loss": eval_loss + 0.2},
                {"step": 2, "loss": max(eval_loss - 0.1, 0.1), "eval_loss": eval_loss},
            ],
        }

    return _backend


def test_full_4_stage_tabular_promotion_and_worse_candidate_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 140
    alt = rng.normal(35.0, 12.0, size=n)
    ast = rng.normal(30.0, 10.0, size=n)
    sex = rng.choice(["M", "F"], size=n)
    y = np.where((alt + ast) > 65.0, "high_risk", "low_risk")
    csv_path = tmp_path / "liver_panel.csv"
    pd.DataFrame({"alt": alt, "ast": ast, "sex": sex, "risk": y}).to_csv(csv_path, index=False)

    db_path = tmp_path / "iter4_mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    bundle_root = tmp_path / "bundles"
    prod_root = tmp_path / "prod"

    # Run 1: Strong candidate -> promoted as initial baseline for model_id='liver_risk'
    cfg_v1 = RunConfig.model_validate(
        {
            "run_id": "liver_v1",
            "model_id": "liver_risk",
            "adapter": "xgboost_clf",
            "dataset": {"path": str(csv_path), "target_column": "risk"},
            "evaluation": {
                "primary_metric": "f1_macro",
                "min_improvement": 0.01,
                "higher_is_better": True,
            },
            "export": {"format": "onnx"},
            "mlflow": {"tracking_uri": tracking_uri, "experiment_name": "iter4-tabular"},
        }
    )
    res_v1 = train_promote_flow(
        cfg_v1,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=bundle_root,
        prod_root=prod_root,
        trainer_kwargs={"estimator_factory": lambda cfg, **_: _GoodTabularEstimator(cfg.seed)},
    )

    assert res_v1["status"] == "promoted"
    assert res_v1["gate_passed"] is True
    assert res_v1["promoted"] is True

    prod_model_dir = prod_root / "liver_risk"
    assert (prod_model_dir / "model.joblib").exists()
    assert (prod_model_dir / "schema.json").exists()
    assert (prod_model_dir / "viz_manifest.json").exists()
    assert (prod_model_dir / "bundle_manifest.json").exists()
    assert (prod_model_dir / "eval_summary.json").exists()
    assert (prod_model_dir / "eval_diff.json").exists()
    assert (prod_model_dir / "plots" / "confusion_matrix.png").exists()
    assert (prod_model_dir / "plots" / "roc_curve.png").exists()
    assert (prod_model_dir / "plots" / "pr_curve.png").exists()
    assert (prod_model_dir / "plots" / "loss_curve.png").exists()

    schema = json.loads((prod_model_dir / "schema.json").read_text(encoding="utf-8"))
    assert schema["required"] == ["alt", "ast", "sex"]
    assert schema["properties"]["alt"]["type"] == "number"
    assert schema["properties"]["sex"]["type"] == "string"

    viz = json.loads((prod_model_dir / "viz_manifest.json").read_text(encoding="utf-8"))
    assert viz["prediction_view"]["primary_component"] == "probability_bars"

    # Run 2: Deliberately worse candidate -> rejected & NEVER overwrites prod/liver_risk
    cfg_v2 = cfg_v1.model_copy(update={"run_id": "liver_v2_worse"})
    res_v2 = train_promote_flow(
        cfg_v2,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=bundle_root,
        prod_root=prod_root,
        trainer_kwargs={"estimator_factory": lambda cfg, **_: _BadTabularEstimator()},
    )

    assert res_v2["status"] == "rejected_by_gate"
    assert res_v2["gate_passed"] is False
    assert res_v2["promoted"] is False

    # Rejected candidate archived under bundles/ with promoted=False
    rejected_manifest = json.loads(
        (bundle_root / "liver_risk" / "liver_v2_worse" / "bundle_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert rejected_manifest["promoted"] is False

    # prod/liver_risk MUST remain liver_v1!
    prod_manifest = json.loads(
        (prod_model_dir / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    assert prod_manifest["run_id"] == "liver_v1"

    # CLI inspect-prod reports liver_risk -> liver_v1
    runner = CliRunner()
    inspect_res = runner.invoke(app, ["inspect-prod", "--prod-dir", str(prod_root)])
    assert inspect_res.exit_code == 0
    assert "liver_risk: run_id=liver_v1" in inspect_res.stdout

    # Verify MLflow recorded gate artifacts and tags
    client = MlflowClient(tracking_uri=tracking_uri)
    run2 = client.get_run(res_v2["mlflow_run_id"])
    assert run2.data.tags["forgeml.status"] == "rejected_by_gate"
    assert run2.data.tags["forgeml.gate_passed"] == "False"
    assert run2.data.metrics["gate_delta"] < 0.0
    eval_artifacts = client.list_artifacts(res_v2["mlflow_run_id"], path="evaluation")
    assert any(a.path.endswith("eval_diff.json") for a in eval_artifacts)


def test_full_4_stage_qlora_lower_is_better_gate_and_product_isolation(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "notes.jsonl"
    samples = [{"prompt": f"Summarize note #{i}", "response": f"Summary #{i}"} for i in range(24)]
    jsonl_path.write_text("\n".join(json.dumps(s) for s in samples), encoding="utf-8")

    db_path = tmp_path / "llm_mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    bundle_root = tmp_path / "bundles"
    prod_root = tmp_path / "prod"

    base_cfg = RunConfig.model_validate(
        {
            "run_id": "llm_v1",
            "model_id": "clinical_llm",
            "adapter": "qlora_sft",
            "task_type": "text_generation",
            "dataset": {
                "path": str(jsonl_path),
                "prompt_column": "prompt",
                "target_column": "response",
            },
            "cleaning": {"drop_duplicates": True, "missing_strategy": "drop"},
            "hyperparameters": {"base_model": "Qwen/Qwen2.5-1.5B-Instruct", "lora_r": 16},
            "evaluation": {
                "primary_metric": "eval_loss",
                "min_improvement": 0.05,
                "higher_is_better": False,
            },
            "export": {"format": "gguf"},
            "mlflow": {"tracking_uri": tracking_uri, "experiment_name": "iter4-llm"},
        }
    )

    # 1. Initial baseline (eval_loss=1.20) -> promoted
    r1 = train_promote_flow(
        base_cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=bundle_root,
        prod_root=prod_root,
        trainer_kwargs={"backend": _make_qlora_backend(1.20)},
    )
    assert r1["status"] == "promoted"

    # 2. Worse eval_loss=1.35 -> rejected, prod remains llm_v1
    r2 = train_promote_flow(
        base_cfg.model_copy(update={"run_id": "llm_v2_worse"}),
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=bundle_root,
        prod_root=prod_root,
        trainer_kwargs={"backend": _make_qlora_backend(1.35)},
    )
    assert r2["status"] == "rejected_by_gate"
    manifest_after_r2 = json.loads(
        (prod_root / "clinical_llm" / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_after_r2["run_id"] == "llm_v1"

    # 3. Better eval_loss=0.95 (delta = +0.25 >= 0.05) -> promoted atomically to llm_v3_winner
    r3 = train_promote_flow(
        base_cfg.model_copy(update={"run_id": "llm_v3_winner"}),
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=bundle_root,
        prod_root=prod_root,
        trainer_kwargs={"backend": _make_qlora_backend(0.95)},
    )
    assert r3["status"] == "promoted"
    assert r3["stages"][2]["delta"] == pytest.approx(0.25)

    manifest_after_r3 = json.loads(
        (prod_root / "clinical_llm" / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_after_r3["run_id"] == "llm_v3_winner"
    assert manifest_after_r3["export_notes"]["gguf"] == "skipped_no_llama_cpp_dir"
    assert (prod_root / "clinical_llm" / "lora_adapter" / "adapter_config.json").exists()
    assert (prod_root / "clinical_llm" / "schema.json").exists()
    assert (prod_root / "clinical_llm" / "viz_manifest.json").exists()
