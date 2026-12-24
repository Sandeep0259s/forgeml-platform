"""Comprehensive tests for Feature Engineering/Selection, 12-Model Tabular Suite,
Binary/Multiclass/Multi-Label/Regression tasks, Custom Adapters, and Auto-Tournament."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_diabetes, load_wine, make_classification, make_regression

from forgeml.config import (
    CleaningConfig,
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    FeatureSelectionConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
)
from forgeml.data.features import audit_features, build_feature_pipeline
from forgeml.progress import RunProgress
from forgeml.serving.app import create_app
from forgeml.tournament import CustomModelEntry, TournamentRequest, run_auto_tournament
from forgeml.trainers.base import DataBundle
from forgeml.trainers.registry import create_trainer, list_adapters, load_custom_adapters
from forgeml.trainers.tabular_trainer import TABULAR_MODEL_CATALOG, list_tabular_models
from forgeml.wizard.profiler import profile_dataset
from pipelines.train_promote_flow import train_promote_flow


def _make_binary_df(n: int = 160, seed: int = 42) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["cat_seg"] = np.where(df["f0"] > 0, "A", "B")
    df["target"] = y.astype(int)
    return df


def test_feature_audit_engineering_and_selection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 150
    x1 = rng.normal(0, 1, size=n)
    x2 = x1 * 1.0001 + rng.normal(0, 1e-4, size=n)  # collinear with x1 (r > 0.99)
    x_skew = np.exp(rng.normal(0, 1.5, size=n))  # strongly skewed positive
    x_noise = rng.normal(0, 1, size=n)
    y = ((x1 + 0.5 * np.log1p(x_skew) + rng.normal(0, 0.3, size=n)) > 1.2).astype(int)

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2_dup": x2,
            "x_skew": x_skew,
            "x_noise": x_noise,
            "const_col": 42,
            "mostly_nan": [np.nan] * (n - 3) + [1.0, 2.0, 3.0],
            "event_date": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
            "region": rng.choice(["north", "south", "east"], size=n),
            "target": y,
        }
    )

    audit = audit_features(df, exclude_columns={"target"})
    assert "const_col" in audit.constant_columns
    assert "mostly_nan" in audit.high_missing_columns
    assert any({p["col_a"], p["col_b"]} == {"x1", "x2_dup"} for p in audit.high_correlation_pairs)
    assert "x_skew" in audit.skewed_columns

    # Profiler embeds feature_audit cleanly
    csv_path = tmp_path / "audit_data.csv"
    df.to_csv(csv_path, index=False)
    prof = profile_dataset(csv_path, target_column="target")
    assert prof.feature_audit is not None
    assert "const_col" in prof.feature_audit.constant_columns

    # Fit zero-leakage pipeline with skew transform, frequency encoding, datetime expansion & MI
    X_raw = df.drop(columns=["target"])
    pipe = build_feature_pipeline(
        adapter_name="linear",
        task_type="classification",
        cleaning=CleaningConfig(missing_strategy="median", clip_outliers_iqr=True),
        feature_engineering=FeatureEngineeringConfig(
            scaling="auto",
            skew_transform="log1p",
            categorical_encoding="frequency",
            extract_datetime=True,
            add_missing_indicators=True,
        ),
        feature_selection=FeatureSelectionConfig(
            drop_constant=True,
            max_missing_ratio=0.9,
            max_correlation=0.98,
            method="mutual_info",
            top_k=5,
        ),
        seed=42,
    )
    Xt = pipe.fit_transform(X_raw, y)
    assert Xt.shape == (n, 5)
    dropped = pipe.named_steps["prep"].col_filter_.dropped_reasons_
    assert "const_col" in dropped
    assert "mostly_nan" in dropped
    assert "x2_dup" in dropped

    # Verify l1 and model_importance selection modes too
    for method in ("l1", "model_importance"):
        pipe_m = build_feature_pipeline(
            adapter_name="random_forest",
            task_type="classification",
            cleaning=CleaningConfig(missing_strategy="median"),
            feature_engineering=FeatureEngineeringConfig(
                scaling="standard",
                skew_transform="yeo_johnson",
                categorical_encoding="ordinal",
            ),
            feature_selection=FeatureSelectionConfig(method=method, top_k=4),
            seed=42,
        )
        Xm = pipe_m.fit_transform(X_raw, y)
        assert Xm.shape[0] == n
        assert 1 <= Xm.shape[1] <= 4


@pytest.mark.parametrize(
    "adapter",
    [
        "linear",
        "naive_bayes",
        "knn",
        "svm",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "mlp",
    ],
)
def test_all_sklearn_binary_classification_adapters(adapter: str, tmp_path: Path) -> None:
    df = _make_binary_df(n=120, seed=11)
    tr_df = df.iloc[:90].reset_index(drop=True)
    va_df = df.iloc[90:].reset_index(drop=True)

    cfg = RunConfig(
        run_id=f"bin_{adapter}",
        model_id=f"bin_{adapter}",
        adapter=adapter,
        task_type="classification",
        dataset=DatasetConfig(
            path=str(tmp_path / "dummy.csv"),
            target_column="target",
            split_strategy="pre_split",
        ),
        hyperparameters=TABULAR_MODEL_CATALOG[adapter].presets.get("default", {}),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    trainer = create_trainer(cfg)
    result = trainer.fit(DataBundle(splits={"train": tr_df, "val": va_df}))
    assert "f1_macro" in result.metrics
    assert "roc_auc" in result.metrics
    assert result.metrics["accuracy"] > 0.55


def test_optional_boosting_adapters_when_installed(tmp_path: Path) -> None:
    df = _make_binary_df(n=200, seed=21)
    tr_df = df.iloc[:150].reset_index(drop=True)
    va_df = df.iloc[150:].reset_index(drop=True)

    for adapter, pkg in [
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("catboost", "catboost"),
    ]:
        try:
            __import__(pkg)
        except ImportError:
            continue
        cfg = RunConfig(
            run_id=f"boost_{adapter}",
            model_id=f"boost_{adapter}",
            adapter=adapter,
            task_type="classification",
            dataset=DatasetConfig(
                path=str(tmp_path / "dummy.csv"),
                target_column="target",
                split_strategy="pre_split",
            ),
            hyperparameters={"n_estimators": 40} if adapter != "catboost" else {"iterations": 40},
            mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
            hardware=HardwareConfig(device="cpu"),
        )
        res = create_trainer(cfg).fit(DataBundle(splits={"train": tr_df, "val": va_df}))
        assert res.metrics["f1_macro"] > 0.65


def test_multiclass_end_to_end_pipeline_and_serving(tmp_path: Path) -> None:
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    csv_path = tmp_path / "wine.csv"
    df.to_csv(csv_path, index=False)

    cfg = RunConfig(
        run_id="wine_rf_v1",
        model_id="wine_mc",
        adapter="random_forest",
        task_type="classification",
        dataset=DatasetConfig(
            path=str(csv_path),
            target_column="target",
            split_strategy="stratified_kfold",
            test_size=0.2,
            n_splits=3,
        ),
        feature_selection=FeatureSelectionConfig(method="model_importance", top_k=10),
        hyperparameters={"n_estimators": 50, "max_depth": 6},
        evaluation=EvaluationConfig(primary_metric="f1_macro", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_name="test-wine-mc",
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
    eval_plots = tmp_path / "eval" / "wine_mc" / "wine_rf_v1" / "plots"
    assert (eval_plots / "confusion_matrix.png").exists()
    assert (eval_plots / "roc_curve.png").exists()

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    sample = df.drop(columns=["target"]).iloc[0].to_dict()
    resp = client.post("/predict/wine_mc", json=sample)
    assert resp.status_code == 200
    body = resp.json()
    assert str(body["prediction"]) in {"0", "1", "2"}
    assert len(body["probabilities"]) == 3


def test_multilabel_classification_end_to_end_and_serving(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 140
    f0 = rng.normal(0, 1, size=n)
    f1 = rng.normal(0, 1, size=n)
    f2 = rng.normal(0, 1, size=n)
    lab_a = (f0 + 0.3 * f1 > 0.0).astype(int)
    lab_b = (f1 - 0.2 * f2 > -0.1).astype(int)
    lab_c = (f2 > 0.2).astype(int)

    # Format 1: single delimited target_column
    delim_labels = []
    for a, b, c in zip(lab_a, lab_b, lab_c, strict=True):
        tags = []
        if a:
            tags.append("cardio")
        if b:
            tags.append("renal")
        if c:
            tags.append("hepatic")
        delim_labels.append(",".join(tags) if tags else "none")

    df_delim = pd.DataFrame({"f0": f0, "f1": f1, "f2": f2, "labels": delim_labels})
    csv_delim = tmp_path / "multilabel_delim.csv"
    df_delim.to_csv(csv_delim, index=False)

    cfg = RunConfig(
        run_id="ml_delim_v1",
        model_id="ml_delim",
        adapter="extra_trees",
        task_type="multilabel_classification",
        dataset=DatasetConfig(
            path=str(csv_delim),
            target_column="labels",
            label_delimiter=",",
            split_strategy="train_val_test",
            test_size=0.2,
            val_size=0.15,
        ),
        hyperparameters={"n_estimators": 40, "max_depth": 8},
        evaluation=EvaluationConfig(primary_metric="f1_macro", min_improvement=0.0),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_name="test-multilabel",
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
    assert (tmp_path / "eval" / "ml_delim" / "ml_delim_v1" / "plots" / "per_label_f1.png").exists()

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    resp = client.post("/predict/ml_delim", json={"f0": 1.5, "f1": 1.2, "f2": 1.0})
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["prediction"], list)
    assert isinstance(body["probabilities"], dict)
    assert "cardio" in body["probabilities"]

    # Format 2: multi-column binary target_columns
    df_cols = pd.DataFrame(
        {"f0": f0, "f1": f1, "f2": f2, "tag_a": lab_a, "tag_b": lab_b, "tag_c": lab_c}
    )
    cfg_cols = RunConfig(
        run_id="ml_cols_v1",
        model_id="ml_cols",
        adapter="linear",
        task_type="multilabel_classification",
        dataset=DatasetConfig(
            path=str(tmp_path / "dummy.csv"),
            target_columns=["tag_a", "tag_b", "tag_c"],
            split_strategy="pre_split",
        ),
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    res_cols = create_trainer(cfg_cols).fit(
        DataBundle(splits={"train": df_cols.iloc[:100], "val": df_cols.iloc[100:]})
    )
    assert "hamming_loss" in res_cols.metrics
    assert res_cols.metrics["f1_macro"] > 0.7


def test_regression_end_to_end_pipeline_and_serving(tmp_path: Path) -> None:
    diab = load_diabetes(as_frame=True)
    df = diab.frame.copy()
    csv_path = tmp_path / "diabetes.csv"
    df.to_csv(csv_path, index=False)

    cfg = RunConfig(
        run_id="diab_linear_v1",
        model_id="diabetes_reg",
        adapter="linear",
        task_type="regression",
        dataset=DatasetConfig(
            path=str(csv_path),
            target_column="target",
            split_strategy="train_val_test",
            test_size=0.2,
            val_size=0.15,
        ),
        feature_engineering=FeatureEngineeringConfig(scaling="auto"),
        hyperparameters={"alpha": 1.0, "penalty": "l2"},
        evaluation=EvaluationConfig(
            primary_metric="rmse",
            higher_is_better=False,
            min_improvement=0.0,
        ),
        export=ExportConfig(
            format="joblib",
            bundle_dir=str(tmp_path / "bundles"),
            prod_dir=str(tmp_path / "prod"),
        ),
        mlflow=MLflowConfig(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment_name="test-reg",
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
    plots_dir = tmp_path / "eval" / "diabetes_reg" / "diab_linear_v1" / "plots"
    assert (plots_dir / "residuals.png").exists()
    assert (plots_dir / "actual_vs_predicted.png").exists()

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    sample = df.drop(columns=["target"]).iloc[0].to_dict()
    resp = client.post("/predict/diabetes_reg", json=sample)
    assert resp.status_code == 200
    assert isinstance(resp.json()["prediction"], float)


def test_custom_class_path_and_dynamic_plugin_adapter(tmp_path: Path) -> None:
    df = _make_binary_df(n=120, seed=99)
    cfg = RunConfig(
        run_id="custom_ada_v1",
        model_id="custom_ada",
        adapter="custom",
        task_type="classification",
        dataset=DatasetConfig(
            path=str(tmp_path / "dummy.csv"),
            target_column="target",
            split_strategy="pre_split",
        ),
        hyperparameters={
            "class_path": "sklearn.ensemble.AdaBoostClassifier",
            "params": {"n_estimators": 30, "random_state": 42},
        },
        mlflow=MLflowConfig(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"),
        hardware=HardwareConfig(device="cpu"),
    )
    res = create_trainer(cfg).fit(DataBundle(splits={"train": df.iloc[:90], "val": df.iloc[90:]}))
    assert res.metrics["f1_macro"] > 0.6

    # Dynamic BaseTrainer plugin dropped into custom_adapters/
    plugin_dir = tmp_path / "custom_adapters"
    plugin_dir.mkdir()
    (plugin_dir / "my_dummy_plugin.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            from forgeml.trainers.base import BaseTrainer, DataBundle, TrainResult
            from forgeml.trainers.registry import register_trainer

            @register_trainer("my_custom_test_plugin")
            class MyCustomTestPlugin(BaseTrainer):
                adapter_name = "my_custom_test_plugin"
                def fit(self, data: DataBundle) -> TrainResult:
                    return TrainResult(metrics={"f1_macro": 0.99})
                def evaluate(self, data: DataBundle) -> dict[str, float]:
                    return {"f1_macro": 0.99}
                def export(self, output_dir: str | Path) -> Path:
                    out = Path(output_dir) / "dummy.bin"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"ok")
                    return out
            """
        ),
        encoding="utf-8",
    )
    loaded = load_custom_adapters(plugin_dir)
    assert "my_dummy_plugin" in loaded
    assert "my_custom_test_plugin" in list_adapters()


def test_auto_tournament_multi_model_multi_split_and_catalog_api(tmp_path: Path) -> None:
    df = _make_binary_df(n=150, seed=55)
    csv_path = tmp_path / "tourney.csv"
    df.to_csv(csv_path, index=False)

    tracker = RunProgress(
        job_id="test_tourney_job",
        run_id="tourney_run",
        model_id="tourney_bin",
        adapter="auto_tournament",
    )
    req = TournamentRequest(
        dataset_path=str(csv_path),
        model_id="tourney_bin",
        task_type="classification",
        target_column="target",
        models=["linear", "random_forest", "decision_tree"],
        custom_models=[
            CustomModelEntry(
                name="AdaBoost",
                class_path="sklearn.ensemble.AdaBoostClassifier",
                params={"n_estimators": 25, "random_state": 42},
            )
        ],
        depth="fast",
        custom_param_grids={"linear": {"C": [0.5, 2.0]}},
        split_schemes=["cv_3fold", "holdout_70_30"],
        feature_selection=FeatureSelectionConfig(drop_constant=True, max_correlation=0.98),
        promote_winner=True,
        seed=42,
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
        tracker=tracker,
    )
    # 2 linear grid trials + 1 random_forest + 1 decision_tree + 1 custom AdaBoost = 5 trials
    assert summary.total_trials == 5
    assert summary.completed_trials == 5
    assert summary.winner is not None
    assert summary.winner.rank == 1
    assert set(summary.winner.per_scheme_scores.keys()) == {"cv_3fold", "holdout_70_30"}
    assert summary.promotion_result is not None
    assert summary.promotion_result["promoted"] is True

    # Verify live tracker received leaderboard updates
    snap = tracker.snapshot()
    assert len(snap["live_metrics"]["leaderboard"]) == 5

    # Verify catalog endpoint & regression compatibility filter (12 base models + stacking_ensemble)
    assert len(list_tabular_models("classification")) == 13
    assert len(list_tabular_models("regression")) == 12  # excludes naive_bayes

    app = create_app(prod_dir=tmp_path / "prod", tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = TestClient(app)
    cat_resp = client.get("/api/models/catalog?task_type=regression")
    assert cat_resp.status_code == 200
    assert len(cat_resp.json()["tabular_models"]) == 12

    # Also verify promoted tournament winner serves cleanly
    sample = df.drop(columns=["target"]).iloc[0].to_dict()
    pred_resp = client.post("/predict/tourney_bin", json=sample)
    assert pred_resp.status_code == 200


def test_auto_tournament_regression_lower_is_better(tmp_path: Path) -> None:
    X, y = make_regression(n_samples=120, n_features=5, noise=5.0, random_state=7)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["y"] = y
    csv_path = tmp_path / "reg_tourney.csv"
    df.to_csv(csv_path, index=False)

    req = TournamentRequest(
        dataset_path=str(csv_path),
        model_id="tourney_reg",
        task_type="regression",
        target_column="y",
        models=["linear", "decision_tree", "random_forest"],
        depth="fast",
        split_schemes=["cv_3fold", "holdout_80_20"],
        promote_winner=False,
    )
    summary = run_auto_tournament(
        req,
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        runs_config_dir=tmp_path / "runs",
    )
    assert summary.primary_metric == "rmse"
    assert summary.higher_is_better is False
    assert summary.completed_trials == 3
    scores = [t.mean_score for t in summary.leaderboard if t.mean_score is not None]
    assert scores == sorted(scores)  # ascending (lowest RMSE is rank #1)


def test_v1_polish_large_svm_integer_coercion_and_job_persistence(tmp_path: Path) -> None:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVR

    from forgeml.progress import RunProgressRegistry
    from forgeml.serving.app import validate_payload_against_schema
    from forgeml.trainers.tabular_trainer import build_tabular_estimator

    # 1. SVM auto-switches to fast linear SVM above 15,000 rows
    cfg_clf = RunConfig(
        run_id="svm_big_clf",
        model_id="svm_big_clf",
        adapter="svm",
        task_type="classification",
        dataset=DatasetConfig(path="dummy.csv", target_column="y"),
    )
    est_clf = build_tabular_estimator(cfg_clf, n_classes=2, device="cpu", n_rows=20_000)
    assert isinstance(est_clf, CalibratedClassifierCV)

    cfg_reg = RunConfig(
        run_id="svm_big_reg",
        model_id="svm_big_reg",
        adapter="svm",
        task_type="regression",
        dataset=DatasetConfig(path="dummy.csv", target_column="y"),
    )
    est_reg = build_tabular_estimator(cfg_reg, n_classes=None, device="cpu", n_rows=20_000)
    assert isinstance(est_reg, LinearSVR)

    # 2. Serving schema accepts exact whole-number float (1.0 -> 1) but still rejects 1.5 / NaN
    schema = {
        "properties": {"count": {"type": "integer"}, "score": {"type": "number"}},
        "required": ["count", "score"],
        "additionalProperties": False,
    }
    good_payload: dict[str, object] = {"count": 3.0, "score": 0.95}
    assert validate_payload_against_schema(good_payload, schema) == []
    assert good_payload["count"] == 3 and isinstance(good_payload["count"], int)

    assert len(validate_payload_against_schema({"count": 3.5, "score": 0.95}, schema)) == 1
    assert len(validate_payload_against_schema({"count": 3, "score": float("nan")}, schema)) == 1

    # 3. Persistent Live Monitor job history survives registry restarts
    hist_file = tmp_path / "jobs_history.json"
    reg1 = RunProgressRegistry(history_path=hist_file)
    j_done = reg1.create(run_id="r_done", model_id="m1", adapter="catboost")
    j_done.complete({"status": "promoted", "promoted": True})
    j_zombie = reg1.create(run_id="r_zombie", model_id="m2", adapter="xgboost")
    j_zombie.start_stage(2, "Training...")
    reg1.persist()

    reg2 = RunProgressRegistry(history_path=hist_file)
    jobs = {j["run_id"]: j for j in reg2.list_jobs()}
    assert jobs["r_done"]["status"] == "promoted"
    assert jobs["r_zombie"]["status"] == "interrupted"
