"""Unit & integration tests for Iteration 3 model adapters and Stage 2 Prefect DAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from typer.testing import CliRunner

from forgeml.cli import app
from forgeml.config import RunConfig
from forgeml.data.validate import validate_and_prepare_splits
from forgeml.trainers.base import DataBundle
from forgeml.trainers.qlora_trainer import QLoRATrainer, build_qlora_spec, format_sft_records
from forgeml.trainers.registry import get_trainer, list_adapters, register_trainer
from forgeml.trainers.xgboost_trainer import XGBoostTrainer
from pipelines.train_promote_flow import train_promote_flow


class _FakeXGBEstimator(BaseEstimator):
    """CPU-safe sklearn-backed stand-in matching XGBoost's eval_set / evals_result API."""

    def __init__(self, *, is_regression: bool = False, seed: int = 42) -> None:
        self.is_regression = is_regression
        self.seed = seed
        self._model = (
            HistGradientBoostingRegressor(max_iter=15, random_state=seed)
            if is_regression
            else HistGradientBoostingClassifier(max_iter=15, random_state=seed)
        )
        self._evals: dict[str, dict[str, list[float]]] = {}

    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: list[tuple[Any, Any]] | None = None,
        verbose: bool = False,
    ) -> _FakeXGBEstimator:
        self._model.fit(X, y)
        self.is_fitted_ = True
        self._evals = {"validation_0": {"logloss": [0.62, 0.45, 0.31]}}
        if eval_set and len(eval_set) > 1:
            self._evals["validation_1"] = {"logloss": [0.65, 0.49, 0.36]}
        return self

    def evals_result(self) -> dict[str, dict[str, list[float]]]:
        return self._evals

    def predict(self, X: Any) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._model.predict_proba(X)


def _fake_xgb_factory(config: RunConfig, *, n_classes: int | None, device: str) -> Any:
    return _FakeXGBEstimator(is_regression=config.task_type == "regression", seed=config.seed)


def _fake_qlora_backend(
    *,
    config: RunConfig,
    spec: Any,
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]] | None,
    device: str,
) -> dict[str, Any]:
    assert len(train_records) > 0
    return {
        "train_loss": 0.92,
        "eval_loss": 1.05,
        "peak_vram_mb": 4120.5,
        "log_history": [
            {"step": 1, "loss": 1.45},
            {"step": 2, "loss": 1.12, "eval_loss": 1.18},
            {"step": 3, "loss": 0.92, "eval_loss": 1.05},
        ],
        "predictor": lambda df: {
            "predictions": [f"echo:{p}" for p in df[config.dataset.prompt_column or "prompt"]],
            "probabilities": None,
            "classes": None,
        },
    }


def test_registry_discovers_builtin_adapters_and_cli_lists_them() -> None:
    adapters = list_adapters()
    assert "xgboost_clf" in adapters
    assert "qlora_sft" in adapters
    assert get_trainer("xgboost_clf") is XGBoostTrainer
    assert get_trainer("qlora_sft") is QLoRATrainer

    with pytest.raises(KeyError, match="Unknown trainer adapter"):
        get_trainer("nonexistent_adapter")

    with pytest.raises(TypeError, match="must subclass BaseTrainer"):
        register_trainer("invalid_cls", object)  # type: ignore[arg-type]

    runner = CliRunner()
    res = runner.invoke(app, ["list-adapters"])
    assert res.exit_code == 0
    assert "xgboost_clf" in res.stdout
    assert "qlora_sft" in res.stdout


def test_xgboost_trainer_mixed_features_missing_values_and_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 120
    alt = rng.normal(35.0, 12.0, size=n)
    ast = rng.normal(30.0, 10.0, size=n)
    sex = rng.choice(["M", "F"], size=n)
    label = np.where((alt + ast) > 65.0, "elevated", "normal")
    df = pd.DataFrame({"alt": alt, "ast": ast, "sex": sex, "label": label})
    # Introduce missing values and an extreme outlier (handled strictly on train split)
    df.loc[0, "alt"] = np.nan
    df.loc[1, "sex"] = None
    df.loc[2, "ast"] = 9999.0

    csv_path = tmp_path / "liver.csv"
    df.to_csv(csv_path, index=False)

    cfg = RunConfig.model_validate(
        {
            "run_id": "liver_xgb_01",
            "model_id": "liver_clf",
            "adapter": "xgboost_clf",
            "task_type": "classification",
            "dataset": {
                "path": str(csv_path),
                "target_column": "label",
                "split_strategy": "train_val_test",
                "test_size": 0.2,
                "val_size": 0.15,
            },
            "cleaning": {
                "drop_duplicates": True,
                "missing_strategy": "median",
                "clip_outliers_iqr": True,
            },
        }
    )

    splits, report = validate_and_prepare_splits(cfg)
    bundle = DataBundle(splits=splits, dataset_hash=report.dataset_hash)

    trainer = XGBoostTrainer(cfg, estimator_factory=_fake_xgb_factory)
    result = trainer.fit(bundle)

    assert result.adapter == "xgboost_clf"
    assert result.train_loss == pytest.approx(0.31)
    assert result.val_loss == pytest.approx(0.36)
    assert len(result.loss_history) == 3
    assert result.metrics["f1_macro"] > 0.65
    assert "roc_auc" in result.metrics
    assert "pr_auc" in result.metrics
    assert "test_f1_macro" in result.metrics

    # Inference handles unseen categorical values cleanly
    unseen_df = pd.DataFrame({"alt": [40.0, np.nan], "ast": [45.0, 20.0], "sex": ["OTHER", "F"]})
    preds = trainer.predict(unseen_df)
    assert len(preds["predictions"]) == 2
    assert set(preds["predictions"]).issubset({"elevated", "normal"})
    assert len(preds["probabilities"]) == 2

    exported = trainer.export(tmp_path / "exported_xgb")
    assert exported.exists()
    assert (tmp_path / "exported_xgb" / "model_metadata.json").exists()
    loaded = joblib.load(exported)
    assert loaded["model_id"] == "liver_clf"
    assert loaded["feature_columns"] == ["alt", "ast", "sex"]


def test_xgboost_trainer_group_kfold_cv_and_regression(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rows = [
        {
            "patient_id": f"p_{i // 3}",
            "x1": float(x1),
            "x2": float(x2),
            "y": float(2.0 * x1 - 0.5 * x2 + rng.normal(0, 0.1)),
        }
        for i, (x1, x2) in enumerate(zip(rng.normal(size=90), rng.normal(size=90), strict=True))
    ]
    csv_path = tmp_path / "reg.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    cfg = RunConfig.model_validate(
        {
            "run_id": "reg_cv_01",
            "model_id": "biomarker_reg",
            "adapter": "xgboost_clf",
            "task_type": "regression",
            "dataset": {
                "path": str(csv_path),
                "target_column": "y",
                "group_column": "patient_id",
                "split_strategy": "group_kfold",
                "n_splits": 4,
            },
            "evaluation": {"primary_metric": "rmse", "higher_is_better": False},
        }
    )

    splits, report = validate_and_prepare_splits(cfg)
    bundle = DataBundle(splits=splits, dataset_hash=report.dataset_hash)
    trainer = XGBoostTrainer(cfg, estimator_factory=_fake_xgb_factory)
    result = trainer.fit(bundle)

    assert "cv_rmse" in result.cv_metrics
    assert "rmse" in result.metrics
    assert "test_rmse" in result.metrics
    assert "patient_id" not in result.feature_names
    assert "cv_fold" not in result.feature_names


def test_real_xgboost_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 3))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    csv_path = tmp_path / "real_xgb.csv"
    pd.DataFrame({"f0": x[:, 0], "f1": x[:, 1], "f2": x[:, 2], "y": y}).to_csv(
        csv_path, index=False
    )

    cfg = RunConfig.model_validate(
        {
            "run_id": "real_xgb_01",
            "model_id": "real_xgb_model",
            "adapter": "xgboost_clf",
            "dataset": {"path": str(csv_path), "target_column": "y"},
            "hyperparameters": {"n_estimators": 20, "max_depth": 3},
        }
    )
    splits, _ = validate_and_prepare_splits(cfg)
    trainer = XGBoostTrainer(cfg)
    result = trainer.fit(DataBundle(splits=splits))
    assert result.train_loss is not None
    assert result.val_loss is not None
    assert len(result.loss_history) == 20


def test_qlora_spec_formatting_and_trainer_lifecycle(tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(
        {
            "run_id": "qlora_unit_01",
            "model_id": "clinical_summarizer",
            "adapter": "qlora_sft",
            "task_type": "text_generation",
            "dataset": {
                "path": "data/raw/inst.jsonl",
                "prompt_column": "prompt",
                "target_column": "response",
            },
            "hyperparameters": {
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "load_in_4bit": True,
                "lora_r": 8,
                "lora_alpha": 16,
                "max_seq_length": 512,
            },
            "evaluation": {"primary_metric": "eval_loss", "higher_is_better": False},
            "export": {"format": "gguf"},
        }
    )

    spec = build_qlora_spec(cfg)
    assert spec.lora_r == 8
    assert spec.max_seq_length == 512

    train_df = pd.DataFrame(
        {"prompt": ["Summarize A", "Summarize B"], "response": ["Resp A", "Resp B"]}
    )
    val_df = pd.DataFrame({"prompt": ["Summarize C"], "response": ["Resp C"]})
    records = format_sft_records(train_df, cfg)
    assert len(records) == 2
    assert "### Instruction:" in records[0]["text"]

    trainer = QLoRATrainer(cfg, backend=_fake_qlora_backend)
    bundle = DataBundle(splits={"train": train_df, "val": val_df})
    result = trainer.fit(bundle)

    assert result.adapter == "qlora_sft"
    assert result.train_loss == pytest.approx(0.92)
    assert result.val_loss == pytest.approx(1.05)
    assert result.metrics["eval_loss"] == pytest.approx(1.05)
    assert result.metrics["perplexity"] > 1.0
    assert result.peak_vram_mb == pytest.approx(4120.5)
    assert len(result.loss_history) == 3

    eval_out = trainer.evaluate(bundle, split="val")
    assert eval_out["eval_loss"] == pytest.approx(1.05)
    pred_out = trainer.predict(val_df)
    assert pred_out["predictions"] == ["echo:Summarize C"]

    exported = trainer.export(tmp_path / "exported_qlora")
    assert (exported / "adapter_config.json").exists()
    assert (tmp_path / "exported_qlora" / "qlora_metadata.json").exists()


def test_prefect_stage1_to_stage2_logs_loss_metrics_and_vram_for_both_adapters(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "stage2_mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"

    # 1. Tabular XGBoost run through Stage 1 -> Stage 2
    rng = np.random.default_rng(123)
    tab_csv = tmp_path / "tab.csv"
    f1 = rng.normal(size=80)
    f2 = rng.normal(size=80)
    pd.DataFrame({"f1": f1, "f2": f2, "y": (f1 + f2 > 0).astype(int)}).to_csv(tab_csv, index=False)

    tab_cfg = RunConfig.model_validate(
        {
            "run_id": "dag_xgb_01",
            "model_id": "dag_tabular",
            "adapter": "xgboost_clf",
            "dataset": {"path": str(tab_csv), "target_column": "y"},
            "hyperparameters": {"n_estimators": 25, "max_depth": 4},
            "mlflow": {"tracking_uri": tracking_uri, "experiment_name": "stage2-integration"},
        }
    )
    tab_res = train_promote_flow(
        tab_cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        stop_after_stage=2,
        trainer_kwargs={"estimator_factory": _fake_xgb_factory},
    )
    assert tab_res["status"] == "completed_stage_2"
    assert len(tab_res["stages"]) == 2
    assert Path(tab_res["stages"][1]["exported_path"]).exists()

    # 2. QLoRA SFT run through Stage 1 -> Stage 2
    llm_jsonl = tmp_path / "inst.jsonl"
    samples = [{"prompt": f"Q{i}", "response": f"A{i}"} for i in range(20)]
    llm_jsonl.write_text("\n".join(json.dumps(s) for s in samples), encoding="utf-8")

    llm_cfg = RunConfig.model_validate(
        {
            "run_id": "dag_qlora_01",
            "model_id": "dag_llm",
            "adapter": "qlora_sft",
            "task_type": "text_generation",
            "dataset": {
                "path": str(llm_jsonl),
                "prompt_column": "prompt",
                "target_column": "response",
            },
            "cleaning": {"drop_duplicates": True, "missing_strategy": "drop"},
            "hyperparameters": {"base_model": "Qwen/Qwen2.5-1.5B-Instruct", "lora_r": 16},
            "evaluation": {"primary_metric": "eval_loss", "higher_is_better": False},
            "export": {"format": "gguf"},
            "mlflow": {"tracking_uri": tracking_uri, "experiment_name": "stage2-integration"},
        }
    )
    llm_res = train_promote_flow(
        llm_cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        stop_after_stage=2,
        trainer_kwargs={"backend": _fake_qlora_backend},
    )
    assert llm_res["status"] == "completed_stage_2"

    # Verify MLflow recorded loss, metrics, peak VRAM, and artifacts for both adapters
    client = MlflowClient(tracking_uri=tracking_uri)
    tab_run = client.get_run(tab_res["mlflow_run_id"])
    assert "train_loss" in tab_run.data.metrics
    assert "val_loss" in tab_run.data.metrics
    assert "f1_macro" in tab_run.data.metrics
    assert "peak_vram_mb" in tab_run.data.metrics
    assert tab_run.data.params["hp.n_estimators"] == "25"

    llm_run = client.get_run(llm_res["mlflow_run_id"])
    assert llm_run.data.metrics["eval_loss"] == pytest.approx(1.05)
    assert llm_run.data.metrics["peak_vram_mb"] == pytest.approx(4120.5)
    assert llm_run.data.params["hp.lora_r"] == "16"
    llm_artifacts = client.list_artifacts(llm_res["mlflow_run_id"], path="model")
    assert any(a.path.endswith("qlora_metadata.json") for a in llm_artifacts)
