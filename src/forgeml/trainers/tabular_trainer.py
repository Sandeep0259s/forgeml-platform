"""Unified 12-model tabular trainer suite supporting binary, multiclass, multilabel & regression."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    hamming_loss,
    jaccard_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, label_binarize
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from forgeml.config import RunConfig
from forgeml.data.features import build_feature_pipeline
from forgeml.progress import get_active_progress
from forgeml.trainers.base import (
    BaseTrainer,
    DataBundle,
    TrainResult,
    VRAMTracker,
    resolve_device,
    set_global_seed,
)
from forgeml.trainers.registry import register_trainer


@dataclass(frozen=True)
class TabularModelSpec:
    """Catalog metadata and tournament presets for a tabular algorithm family."""

    name: str
    display_name: str
    family: str
    supported_tasks: tuple[str, ...]
    needs_scaling: bool
    presets: dict[str, dict[str, Any]]


TABULAR_MODEL_CATALOG: dict[str, TabularModelSpec] = {
    "linear": TabularModelSpec(
        name="linear",
        display_name="Linear (Logistic / Ridge / Lasso)",
        family="Linear",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=True,
        presets={
            "default": {"C": 1.0, "alpha": 1.0, "max_iter": 1000},
            "regularized": {"C": 0.2, "alpha": 5.0, "max_iter": 1000},
            "flexible": {"C": 5.0, "alpha": 0.1, "max_iter": 1000},
        },
    ),
    "naive_bayes": TabularModelSpec(
        name="naive_bayes",
        display_name="Naive Bayes (GaussianNB)",
        family="Probabilistic",
        supported_tasks=("classification", "multilabel_classification"),
        needs_scaling=True,
        presets={
            "default": {"var_smoothing": 1e-9},
            "smoothed": {"var_smoothing": 1e-6},
        },
    ),
    "knn": TabularModelSpec(
        name="knn",
        display_name="k-Nearest Neighbors (k-NN)",
        family="Distance",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=True,
        presets={
            "default": {"n_neighbors": 5, "weights": "distance"},
            "smooth": {"n_neighbors": 15, "weights": "distance"},
        },
    ),
    "svm": TabularModelSpec(
        name="svm",
        display_name="Support Vector Machine (SVC / SVR)",
        family="Kernel",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=True,
        presets={
            "default": {"C": 1.0, "kernel": "rbf"},
            "strong_margin": {"C": 5.0, "kernel": "rbf"},
            "linear_kernel": {"C": 1.0, "kernel": "linear"},
        },
    ),
    "decision_tree": TabularModelSpec(
        name="decision_tree",
        display_name="Decision Tree (CART)",
        family="Tree",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"max_depth": 6, "min_samples_leaf": 4},
            "deep": {"max_depth": 12, "min_samples_leaf": 2},
        },
    ),
    "random_forest": TabularModelSpec(
        name="random_forest",
        display_name="Random Forest",
        family="Bagging Ensemble",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"n_estimators": 200, "max_depth": 10},
            "deep": {"n_estimators": 300, "max_depth": None},
        },
    ),
    "extra_trees": TabularModelSpec(
        name="extra_trees",
        display_name="Extra Trees",
        family="Bagging Ensemble",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"n_estimators": 200, "max_depth": 12},
            "deep": {"n_estimators": 300, "max_depth": None},
        },
    ),
    "gradient_boosting": TabularModelSpec(
        name="gradient_boosting",
        display_name="HistGradientBoosting (sklearn)",
        family="GBDT",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"max_iter": 200, "max_depth": 6, "learning_rate": 0.05},
            "regularized": {"max_iter": 250, "max_depth": 4, "learning_rate": 0.03},
        },
    ),
    "xgboost": TabularModelSpec(
        name="xgboost",
        display_name="XGBoost (GPU/CPU)",
        family="GBDT",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05},
            "regularized": {
                "n_estimators": 250,
                "max_depth": 4,
                "learning_rate": 0.03,
                "reg_lambda": 3.0,
            },
            "expressive": {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.05},
        },
    ),
    "lightgbm": TabularModelSpec(
        name="lightgbm",
        display_name="LightGBM",
        family="GBDT",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.05},
            "regularized": {
                "n_estimators": 250,
                "num_leaves": 15,
                "learning_rate": 0.03,
                "reg_lambda": 2.0,
            },
        },
    ),
    "catboost": TabularModelSpec(
        name="catboost",
        display_name="CatBoost",
        family="GBDT",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=False,
        presets={
            "default": {"iterations": 250, "depth": 6, "learning_rate": 0.05},
            "shallow": {"iterations": 300, "depth": 4, "learning_rate": 0.04},
        },
    ),
    "mlp": TabularModelSpec(
        name="mlp",
        display_name="Neural Net (MLP)",
        family="Neural Network",
        supported_tasks=("classification", "multilabel_classification", "regression"),
        needs_scaling=True,
        presets={
            "default": {"hidden_layer_sizes": [128, 64], "max_iter": 300, "alpha": 1e-3},
            "compact": {"hidden_layer_sizes": [64, 32], "max_iter": 300, "alpha": 1e-2},
        },
    ),
    "stacking_ensemble": TabularModelSpec(
        name="stacking_ensemble",
        display_name="Stacking / Blending Ensemble",
        family="Ensemble",
        supported_tasks=("classification", "regression"),
        needs_scaling=True,
        presets={
            "default": {"mode": "stacking", "cv": 3},
            "soft_blend": {"mode": "blend"},
        },
    ),
    # v2.2 Unsupervised Anomaly Detection
    "isolation_forest": TabularModelSpec(
        name="isolation_forest",
        display_name="Isolation Forest",
        family="Anomaly Detection",
        supported_tasks=("anomaly_detection",),
        needs_scaling=False,
        presets={
            "default": {"n_estimators": 200, "contamination": "auto"},
            "strict_5pct": {"n_estimators": 200, "contamination": 0.05},
        },
    ),
    "lof": TabularModelSpec(
        name="lof",
        display_name="Local Outlier Factor (LOF)",
        family="Anomaly Detection",
        supported_tasks=("anomaly_detection",),
        needs_scaling=True,
        presets={
            "default": {"n_neighbors": 20, "contamination": "auto"},
            "strict_5pct": {"n_neighbors": 20, "contamination": 0.05},
        },
    ),
    "one_class_svm": TabularModelSpec(
        name="one_class_svm",
        display_name="One-Class SVM",
        family="Anomaly Detection",
        supported_tasks=("anomaly_detection",),
        needs_scaling=True,
        presets={"default": {"nu": 0.05, "kernel": "rbf"}},
    ),
    "autoencoder": TabularModelSpec(
        name="autoencoder",
        display_name="PyTorch Autoencoder",
        family="Anomaly Detection (DL)",
        supported_tasks=("anomaly_detection",),
        needs_scaling=True,
        presets={
            "default": {"hidden_dim": 32, "latent_dim": 8, "epochs": 25, "contamination": 0.05}
        },
    ),
    # v2.2 Unsupervised Clustering
    "kmeans": TabularModelSpec(
        name="kmeans",
        display_name="K-Means Clustering",
        family="Clustering",
        supported_tasks=("clustering",),
        needs_scaling=True,
        presets={
            "k_3": {"n_clusters": 3},
            "k_4": {"n_clusters": 4},
            "k_6": {"n_clusters": 6},
        },
    ),
    "hdbscan": TabularModelSpec(
        name="hdbscan",
        display_name="HDBSCAN Density Clustering",
        family="Clustering",
        supported_tasks=("clustering",),
        needs_scaling=True,
        presets={"default": {"min_cluster_size": 10}, "coarse": {"min_cluster_size": 25}},
    ),
    "gmm": TabularModelSpec(
        name="gmm",
        display_name="Gaussian Mixture (GMM)",
        family="Clustering",
        supported_tasks=("clustering",),
        needs_scaling=True,
        presets={"k_3": {"n_components": 3}, "k_4": {"n_components": 4}},
    ),
    # v2.2 Learning-to-Rank
    "xgb_ranker": TabularModelSpec(
        name="xgb_ranker",
        display_name="XGBoost Ranker (NDCG)",
        family="Learning-to-Rank",
        supported_tasks=("learning_to_rank",),
        needs_scaling=False,
        presets={"default": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05}},
    ),
    "lgbm_ranker": TabularModelSpec(
        name="lgbm_ranker",
        display_name="LightGBM Ranker (LambdaRank)",
        family="Learning-to-Rank",
        supported_tasks=("learning_to_rank",),
        needs_scaling=False,
        presets={"default": {"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.05}},
    ),
    "catboost_ranker": TabularModelSpec(
        name="catboost_ranker",
        display_name="CatBoost Ranker (YetiRank)",
        family="Learning-to-Rank",
        supported_tasks=("learning_to_rank",),
        needs_scaling=False,
        presets={"default": {"iterations": 250, "depth": 6, "learning_rate": 0.05}},
    ),
    "sklearn_ranker": TabularModelSpec(
        name="sklearn_ranker",
        display_name="HistGB Ranker (sklearn)",
        family="Learning-to-Rank",
        supported_tasks=("learning_to_rank",),
        needs_scaling=False,
        presets={"default": {"max_iter": 200, "max_depth": 6, "learning_rate": 0.05}},
    ),
}


def canonical_adapter_name(adapter: str) -> str:
    """Map legacy aliases (xgboost_clf, lightgbm_clf) to canonical adapter names."""
    return {"xgboost_clf": "xgboost", "lightgbm_clf": "lightgbm"}.get(adapter, adapter)


def list_tabular_models(task_type: str | None = None) -> list[dict[str, Any]]:
    """Return catalog entries for all tabular models (optionally filtered by task_type)."""
    out: list[dict[str, Any]] = []
    for spec in TABULAR_MODEL_CATALOG.values():
        if task_type and task_type not in spec.supported_tasks:
            continue
        out.append(
            {
                "name": spec.name,
                "display_name": spec.display_name,
                "family": spec.family,
                "supported_tasks": list(spec.supported_tasks),
                "needs_scaling": spec.needs_scaling,
                "presets": list(spec.presets.keys()),
            }
        )
    return out


def _build_xgb_live_callback(
    xgb_mod: Any,
    *,
    total_rounds: int,
    label_prefix: str = "Boosting round",
    record_curve: bool = True,
) -> Any | None:
    tracker = get_active_progress()
    if tracker is None:
        return None

    class _XGBLiveProgressCallback(xgb_mod.callback.TrainingCallback):
        def after_iteration(self, model: Any, epoch: int, evals_log: dict[str, Any]) -> bool:
            step = epoch + 1
            tr_series = next(iter(evals_log.get("validation_0", {}).values()), [])
            va_series = next(iter(evals_log.get("validation_1", {}).values()), [])
            tr_val = float(tr_series[-1]) if tr_series else None
            va_val = float(va_series[-1]) if va_series else None
            detail = f"{label_prefix} {step}/{total_rounds}"
            if tr_val is not None:
                detail += f" · train_loss={tr_val:.4f}"
            if va_val is not None:
                detail += f" · val_loss={va_val:.4f}"
            if record_curve:
                tracker.record_step(
                    step=step,
                    total_steps=total_rounds,
                    train_loss=tr_val,
                    val_loss=va_val,
                    detail=detail,
                )
            else:
                tracker.record_step(step=step, total_steps=total_rounds, detail=detail)
            if step == 1 or step == total_rounds or step % max(1, total_rounds // 6) == 0:
                tracker.log(f"[Stage 2] {detail}")
            return False

    return _XGBLiveProgressCallback()


def _filter_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def build_tabular_estimator(
    config: RunConfig,
    *,
    n_classes: int | None,
    device: str,
    live_label: str = "Boosting round",
    record_curve: bool = True,
    n_rows: int | None = None,
) -> Any:
    """Instantiate the configured tabular estimator for the requested task type."""
    canon = canonical_adapter_name(config.adapter)
    task = config.task_type
    hp = dict(config.hyperparameters)
    seed = config.seed
    is_reg = task == "regression"
    is_multilabel = task == "multilabel_classification"

    if canon == "linear":
        if is_reg:
            penalty = hp.pop("penalty", "l2")
            if penalty == "l1":
                return Lasso(**_filter_kwargs(Lasso, {"random_state": seed, **hp}))
            if penalty == "elasticnet":
                return ElasticNet(**_filter_kwargs(ElasticNet, {"random_state": seed, **hp}))
            return Ridge(**_filter_kwargs(Ridge, {"random_state": seed, **hp}))
        base_clf = LogisticRegression(
            **_filter_kwargs(LogisticRegression, {"max_iter": 1000, "random_state": seed, **hp})
        )
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "naive_bayes":
        if is_reg:
            raise ValueError("naive_bayes only supports classification and multilabel tasks.")
        base_clf = GaussianNB(**_filter_kwargs(GaussianNB, hp))
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "knn":
        if is_reg:
            return KNeighborsRegressor(**_filter_kwargs(KNeighborsRegressor, hp))
        base_clf = KNeighborsClassifier(**_filter_kwargs(KNeighborsClassifier, hp))
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "svm":
        force_rbf = bool(hp.pop("force_rbf", False))
        use_linear_svm = n_rows is not None and n_rows > 15_000 and not force_rbf
        if use_linear_svm:
            if is_reg:
                return LinearSVR(
                    **_filter_kwargs(LinearSVR, {"random_state": seed, "max_iter": 2000, **hp})
                )
            base_lsvc = LinearSVC(
                **_filter_kwargs(LinearSVC, {"random_state": seed, "max_iter": 2000, **hp})
            )
            cal = CalibratedClassifierCV(base_lsvc, cv=3)
            return MultiOutputClassifier(cal) if is_multilabel else cal
        if is_reg:
            return SVR(**_filter_kwargs(SVR, hp))
        base_clf = SVC(**_filter_kwargs(SVC, {"probability": True, "random_state": seed, **hp}))
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "decision_tree":
        if is_reg:
            return DecisionTreeRegressor(
                **_filter_kwargs(DecisionTreeRegressor, {"random_state": seed, **hp})
            )
        base_clf = DecisionTreeClassifier(
            **_filter_kwargs(DecisionTreeClassifier, {"random_state": seed, **hp})
        )
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "random_forest":
        if is_reg:
            return RandomForestRegressor(
                **_filter_kwargs(
                    RandomForestRegressor,
                    {"n_estimators": 200, "random_state": seed, "n_jobs": -1, **hp},
                )
            )
        base_clf = RandomForestClassifier(
            **_filter_kwargs(
                RandomForestClassifier,
                {"n_estimators": 200, "random_state": seed, "n_jobs": -1, **hp},
            )
        )
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "extra_trees":
        if is_reg:
            return ExtraTreesRegressor(
                **_filter_kwargs(
                    ExtraTreesRegressor,
                    {"n_estimators": 200, "random_state": seed, "n_jobs": -1, **hp},
                )
            )
        base_clf = ExtraTreesClassifier(
            **_filter_kwargs(
                ExtraTreesClassifier,
                {"n_estimators": 200, "random_state": seed, "n_jobs": -1, **hp},
            )
        )
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "gradient_boosting":
        if is_reg:
            return HistGradientBoostingRegressor(
                **_filter_kwargs(HistGradientBoostingRegressor, {"random_state": seed, **hp})
            )
        base_clf = HistGradientBoostingClassifier(
            **_filter_kwargs(HistGradientBoostingClassifier, {"random_state": seed, **hp})
        )
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "mlp":
        if isinstance(hp.get("hidden_layer_sizes"), list):
            hp["hidden_layer_sizes"] = tuple(int(x) for x in hp["hidden_layer_sizes"])
        if is_reg:
            return MLPRegressor(
                **_filter_kwargs(MLPRegressor, {"max_iter": 300, "random_state": seed, **hp})
            )
        base_clf = MLPClassifier(
            **_filter_kwargs(MLPClassifier, {"max_iter": 300, "random_state": seed, **hp})
        )
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is required for 'lightgbm'. Install via: pip install -e '.[tabular]'"
            ) from exc
        hp.setdefault("random_state", seed)
        default_lgb_jobs = (
            1
            if threading.current_thread() is not threading.main_thread()
            else min(4, os.cpu_count() or 4)
        )
        hp.setdefault("n_jobs", default_lgb_jobs)
        hp.setdefault("verbose", -1)
        if is_reg:
            return lgb.LGBMRegressor(**hp)
        base_clf = lgb.LGBMClassifier(**hp)
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "catboost":
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "catboost is required for 'catboost'. Install via: pip install -e '.[tabular]'"
            ) from exc
        hp.setdefault("random_seed", seed)
        hp.setdefault("verbose", 0)
        hp.setdefault("allow_writing_files", False)
        if is_reg:
            return CatBoostRegressor(**hp)
        base_clf = CatBoostClassifier(**hp)
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "xgboost":
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for 'xgboost'. Install via: pip install -e '.[tabular]'"
            ) from exc
        hp.setdefault("random_state", seed)
        hp.setdefault("n_jobs", -1)
        if device == "cuda" and "device" not in hp:
            hp.setdefault("tree_method", "hist")
            hp["device"] = "cuda"
        total_rounds = int(hp.get("n_estimators", 100))
        if not is_multilabel:
            cb = _build_xgb_live_callback(
                xgb, total_rounds=total_rounds, label_prefix=live_label, record_curve=record_curve
            )
            if cb is not None:
                cbs = list(hp.get("callbacks") or [])
                cbs.append(cb)
                hp["callbacks"] = cbs
        if is_reg:
            hp.setdefault("eval_metric", "rmse")
            return xgb.XGBRegressor(**hp)
        if n_classes is not None and n_classes > 2:
            hp.setdefault("eval_metric", "mlogloss")
        else:
            hp.setdefault("eval_metric", "logloss")
        base_clf = xgb.XGBClassifier(**hp)
        return MultiOutputClassifier(base_clf) if is_multilabel else base_clf

    if canon == "stacking_ensemble":
        from forgeml.trainers.stacking_trainer import build_stacking_estimator

        return build_stacking_estimator(
            config,
            device=device,
            n_classes=n_classes,
            n_rows=n_rows,
            build_base_fn=build_tabular_estimator,
        )

    if canon == "custom":
        class_path = hp.get("class_path")
        if not class_path or not isinstance(class_path, str) or "." not in class_path:
            raise ValueError(
                "adapter='custom' requires hyperparameters.class_path "
                "(e.g. 'sklearn.ensemble.AdaBoostClassifier')."
            )
        module_name, cls_name = class_path.rsplit(".", 1)
        mod = importlib.import_module(module_name)
        est_cls = getattr(mod, cls_name)
        raw_params = dict(hp.get("params") or {})
        est = est_cls(**_filter_kwargs(est_cls, raw_params))
        return MultiOutputClassifier(est) if is_multilabel else est

    raise ValueError(f"Unsupported tabular adapter '{config.adapter}'.")


def _recall_at_fpr(y_true: np.ndarray, pos_prob: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, pos_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid[-1]) if len(valid) else 0.0


def _expected_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_matrix: dict[str, float] | Any,
) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    fp = float(np.sum((yt == 0) & (yp == 1)))
    fn = float(np.sum((yt == 1) & (yp == 0)))
    tp = float(np.sum((yt == 1) & (yp == 1)))
    tn = float(np.sum((yt == 0) & (yp == 0)))
    if isinstance(cost_matrix, dict):
        fp_c = float(cost_matrix.get("fp_cost", 1.0))
        fn_c = float(cost_matrix.get("fn_cost", 1.0))
        tp_b = float(cost_matrix.get("tp_benefit", 0.0))
        tn_b = float(cost_matrix.get("tn_benefit", 0.0))
    else:
        fp_c = float(getattr(cost_matrix, "fp_cost", 1.0))
        fn_c = float(getattr(cost_matrix, "fn_cost", 1.0))
        tp_b = float(getattr(cost_matrix, "tp_benefit", 0.0))
        tn_b = float(getattr(cost_matrix, "tn_benefit", 0.0))
    return float((fp * fp_c + fn * fn_c - tp * tp_b - tn * tn_b) / max(len(yt), 1))


def compute_tabular_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    task_type: str,
    n_classes: int | None,
    cost_matrix: Any = None,
) -> dict[str, float]:
    """Compute comprehensive metrics for binary, multiclass, multilabel, and regression tasks."""
    if task_type == "regression":
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        metrics: dict[str, float] = {
            "rmse": float(root_mean_squared_error(y_t, y_p)),
            "mae": float(mean_absolute_error(y_t, y_p)),
            "r2": float(r2_score(y_t, y_p)),
        }
        non_zero = np.abs(y_t) > 1e-8
        if np.any(non_zero):
            metrics["mape"] = float(
                np.mean(np.abs((y_t[non_zero] - y_p[non_zero]) / y_t[non_zero]))
            )
        denom = np.abs(y_t) + np.abs(y_p)
        valid_smape = denom > 1e-8
        if np.any(valid_smape):
            metrics["smape"] = float(
                100.0
                * np.mean(2.0 * np.abs(y_p[valid_smape] - y_t[valid_smape]) / denom[valid_smape])
            )
        if np.all(y_t >= 0) and np.all(y_p >= -0.99):
            metrics["rmsle"] = float(
                root_mean_squared_error(np.log1p(y_t), np.log1p(np.maximum(y_p, 0.0)))
            )
        return metrics

    if task_type == "multilabel_classification":
        return {
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "f1_samples": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
            "subset_accuracy": float(accuracy_score(y_true, y_pred)),
            "hamming_loss": float(hamming_loss(y_true, y_pred)),
            "jaccard_macro": float(jaccard_score(y_true, y_pred, average="macro", zero_division=0)),
        }

    # Binary & Multiclass classification
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if n_classes == 2:
        metrics["f0_5"] = float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0))
        metrics["f2"] = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
        if cost_matrix is not None:
            metrics["expected_cost"] = _expected_cost(y_true, y_pred, cost_matrix)

    if y_proba is not None:
        labels = list(range(n_classes)) if n_classes else None
        with contextlib.suppress(ValueError):
            metrics["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
        if n_classes == 2 and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            pos_prob = y_proba[:, 1]
            with contextlib.suppress(ValueError):
                metrics["roc_auc"] = float(roc_auc_score(y_true, pos_prob))
                metrics["pr_auc"] = float(average_precision_score(y_true, pos_prob))
                metrics["brier_score"] = float(brier_score_loss(y_true, pos_prob))
                metrics["recall_at_1pct_fpr"] = _recall_at_fpr(y_true, pos_prob, 0.01)
                metrics["recall_at_5pct_fpr"] = _recall_at_fpr(y_true, pos_prob, 0.05)
        elif n_classes and n_classes > 2 and y_proba.ndim == 2 and y_proba.shape[1] == n_classes:
            with contextlib.suppress(ValueError):
                metrics["roc_auc_ovr"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
                )
            with contextlib.suppress(ValueError):
                y_bin = label_binarize(y_true, classes=list(range(n_classes)))
                metrics["pr_auc_macro"] = float(
                    average_precision_score(y_bin, y_proba, average="macro")
                )
    return metrics


def optimize_binary_threshold(
    y_true: np.ndarray,
    pos_prob: np.ndarray,
    *,
    metric: str = "f1_macro",
    cost_matrix: Any = None,
) -> tuple[float, float]:
    """Sweep probability thresholds on OOF/val split to optimize asymmetric metrics or cost."""
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(pos_prob, dtype=float)
    lower_is_better = metric in {"expected_cost", "log_loss", "brier_score"}
    best_thr = 0.5
    best_val = float("inf") if lower_is_better else -float("inf")

    for thr in np.linspace(0.05, 0.95, 91):
        yp = (probs >= thr).astype(int)
        if metric == "expected_cost" and cost_matrix is not None:
            score = _expected_cost(yt, yp, cost_matrix)
        elif metric == "f0_5":
            score = float(fbeta_score(yt, yp, beta=0.5, zero_division=0))
        elif metric == "f2":
            score = float(fbeta_score(yt, yp, beta=2.0, zero_division=0))
        elif metric == "accuracy":
            score = float(accuracy_score(yt, yp))
        else:
            score = float(f1_score(yt, yp, average="macro", zero_division=0))

        is_better = score < best_val if lower_is_better else score > best_val
        if is_better:
            best_val = score
            best_thr = float(round(thr, 4))
    return best_thr, round(best_val, 6)


def fit_ood_profile(df: pd.DataFrame, feature_columns: list[str]) -> dict[str, Any]:
    """Fit a compact train-split feature distribution profile for fast inference OOD scoring."""
    numeric_stats: dict[str, dict[str, float]] = {}
    cat_vocab: dict[str, list[str]] = {}
    for col in feature_columns:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            arr = series.to_numpy(dtype=float)
            std = float(np.std(arr))
            numeric_stats[col] = {
                "mean": round(float(np.mean(arr)), 6),
                "std": round(std if std > 1e-8 else 1.0, 6),
                "p01": round(float(np.percentile(arr, 1)), 6),
                "p99": round(float(np.percentile(arr, 99)), 6),
            }
        elif series.nunique() <= 500:
            cat_vocab[col] = sorted(str(v) for v in series.unique().tolist())
    return {"numeric": numeric_stats, "categorical": cat_vocab}


def score_ood_record(
    record: dict[str, Any], ood_profile: dict[str, Any] | None
) -> tuple[float, list[str]]:
    """Compute lightweight OOD score (0..1) and warning reasons for an inference payload."""
    if not ood_profile:
        return 0.0, []
    z_scores: list[float] = []
    reasons: list[str] = []
    for col, stats in (ood_profile.get("numeric") or {}).items():
        if col not in record or record[col] is None:
            continue
        try:
            val = float(record[col])
        except (TypeError, ValueError):
            continue
        z = abs(val - stats["mean"]) / max(stats["std"], 1e-8)
        z_scores.append(z)
        if (
            z > 4.0
            or val < stats["p01"] - 3.0 * stats["std"]
            or val > stats["p99"] + 3.0 * stats["std"]
        ):
            reasons.append(f"{col}={val:.3g} (z={z:.1f} outside train range)")
    for col, vocab in (ood_profile.get("categorical") or {}).items():
        if col in record and record[col] is not None and str(record[col]) not in vocab:
            reasons.append(f"{col}='{record[col]}' unseen in training data")
            z_scores.append(5.0)
    if not z_scores:
        return 0.0, reasons
    max_z = max(z_scores)
    ood_score = round(float(1.0 - np.exp(-max_z / 2.5)), 4)
    return ood_score, reasons[:5]


class TabularTrainer(BaseTrainer):
    """Unified tabular adapter supporting all 12 model families & 4 tabular problem types."""

    adapter_name: str = "tabular"

    def __init__(
        self,
        config: RunConfig,
        *,
        estimator_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(config)
        self.adapter_name = config.adapter
        self._estimator_factory = estimator_factory or build_tabular_estimator
        self.pipeline_: Pipeline | None = None
        self.label_encoder_: LabelEncoder | None = None
        self.mlb_: MultiLabelBinarizer | None = None
        self.feature_columns_: list[str] = []
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.n_classes_: int | None = None
        self.multilabel_classes_: list[str] = []
        self.feature_selection_report_: dict[str, Any] = {}
        self.decision_threshold_: float = 0.5
        self.ood_profile_: dict[str, Any] = {}

    def _select_raw_features(self, df: pd.DataFrame) -> list[str]:
        ds = self.config.dataset
        excluded = {
            c
            for c in (
                ds.target_column,
                ds.group_column,
                "cv_fold",
                *ds.target_columns,
            )
            if c
        }
        cols = [str(c) for c in df.columns if c not in excluded]
        if not cols:
            raise ValueError(
                "No feature columns left after excluding target/group/cv_fold columns."
            )
        return cols

    def _encode_target(self, df: pd.DataFrame, *, fit: bool) -> np.ndarray:
        ds = self.config.dataset
        task = self.config.task_type

        if task == "regression":
            if not ds.target_column:
                raise ValueError("dataset.target_column is required for regression.")
            return df[ds.target_column].to_numpy(dtype=float)

        if task == "multilabel_classification":
            if ds.target_columns:
                if fit:
                    self.multilabel_classes_ = list(ds.target_columns)
                    self.n_classes_ = len(self.multilabel_classes_)
                return df[self.multilabel_classes_].fillna(0).astype(int).to_numpy()
            if not ds.target_column:
                raise ValueError(
                    "multilabel_classification requires target_column or target_columns."
                )
            delim = ds.label_delimiter
            parsed_lists = [
                [lbl.strip() for lbl in str(v).split(delim) if lbl.strip()]
                if pd.notna(v) and str(v).strip()
                else []
                for v in df[ds.target_column].tolist()
            ]
            if fit:
                self.mlb_ = MultiLabelBinarizer()
                encoded = self.mlb_.fit_transform(parsed_lists)
                self.multilabel_classes_ = [str(c) for c in self.mlb_.classes_]
                self.n_classes_ = len(self.multilabel_classes_)
                return encoded
            if self.mlb_ is None:
                raise RuntimeError("MultiLabelBinarizer has not been fitted yet.")
            return self.mlb_.transform(parsed_lists)

        # Binary or multiclass classification
        if not ds.target_column:
            raise ValueError("dataset.target_column is required for classification.")
        raw_y = df[ds.target_column].to_numpy()
        if fit:
            self.label_encoder_ = LabelEncoder()
            encoded = self.label_encoder_.fit_transform(raw_y)
            self.n_classes_ = len(self.label_encoder_.classes_)
            return encoded
        if self.label_encoder_ is None:
            raise RuntimeError("LabelEncoder has not been fitted yet.")
        return self.label_encoder_.transform(raw_y)

    def _fit_single_pipeline(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        *,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        device: str,
        live_label: str = "Boosting round",
        record_curve: bool = True,
    ) -> tuple[Pipeline, list[dict[str, float]], float | None, float | None]:
        canon = canonical_adapter_name(self.config.adapter)
        feat_pipe = build_feature_pipeline(
            cleaning=self.config.cleaning,
            feature_engineering=self.config.feature_engineering,
            feature_selection=self.config.feature_selection,
            adapter_name=canon,
            task_type=self.config.task_type,
            seed=self.config.seed,
        )
        X_train_t = feat_pipe.fit_transform(X_train, y_train)

        factory_sig = inspect.signature(self._estimator_factory)
        factory_kwargs: dict[str, Any] = {"n_classes": self.n_classes_, "device": device}
        if "live_label" in factory_sig.parameters:
            factory_kwargs["live_label"] = live_label
        if "record_curve" in factory_sig.parameters:
            factory_kwargs["record_curve"] = record_curve
        if "n_rows" in factory_sig.parameters:
            factory_kwargs["n_rows"] = len(X_train)
        estimator = self._estimator_factory(self.config, **factory_kwargs)

        fit_kwargs: dict[str, Any] = {}
        fit_sig = inspect.signature(estimator.fit)
        if self.config.task_type != "multilabel_classification":
            if "eval_X" in fit_sig.parameters and "eval_y" in fit_sig.parameters:
                if X_val is not None and y_val is not None:
                    X_val_t = feat_pipe.transform(X_val)
                    fit_kwargs["eval_X"] = (X_train_t, X_val_t)
                    fit_kwargs["eval_y"] = (y_train, y_val)
                else:
                    fit_kwargs["eval_X"] = (X_train_t,)
                    fit_kwargs["eval_y"] = (y_train,)
            elif "eval_set" in fit_sig.parameters:
                eval_set: list[tuple[Any, np.ndarray]] = [(X_train_t, y_train)]
                if X_val is not None and y_val is not None:
                    X_val_t = feat_pipe.transform(X_val)
                    eval_set.append((X_val_t, y_val))
                fit_kwargs["eval_set"] = eval_set
                if "verbose" in fit_sig.parameters:
                    fit_kwargs["verbose"] = False

        # Optional probability calibration (Platt sigmoid or Isotonic) strictly on train split;
        # avoid a throwaway pre-fit when CalibratedClassifierCV will fit CV folds directly.
        cal_method = self.config.evaluation.calibration
        use_calibration = (
            cal_method in {"sigmoid", "isotonic"}
            and self.config.task_type == "classification"
            and len(y_train) >= 15
        )
        calibrated_ok = False
        if use_calibration:
            with contextlib.suppress(Exception):
                min_cls = int(np.min(np.bincount(np.asarray(y_train, dtype=int))))
                # Stacking already runs internal OOF CV, so cap calibration folds at 2 for speed
                max_cal_cv = 2 if canon == "stacking_ensemble" else 3
                cv_cal = min(max_cal_cv, min_cls)
                if cv_cal >= 2:
                    cal_est = CalibratedClassifierCV(
                        self._estimator_factory(self.config, **factory_kwargs),
                        method=cal_method,
                        cv=cv_cal,
                    )
                    cal_est.fit(X_train_t, y_train)
                    estimator = cal_est
                    calibrated_ok = True

        if not calibrated_ok:
            estimator.fit(X_train_t, y_train, **fit_kwargs)
            # Strip transient live-progress callbacks so exported model.joblib stays picklable
            if hasattr(estimator, "callbacks") and estimator.callbacks:
                with contextlib.suppress(Exception):
                    estimator.set_params(callbacks=None)

        pipeline = Pipeline([("preprocessor", feat_pipe), ("estimator", estimator)])

        loss_history: list[dict[str, float]] = []
        train_loss: float | None = None
        val_loss: float | None = None
        if hasattr(estimator, "evals_result"):
            with contextlib.suppress(Exception):
                evals = estimator.evals_result()
                train_series = next(iter(evals.get("validation_0", {}).values()), [])
                val_series = next(iter(evals.get("validation_1", {}).values()), [])
                for step, tr_val in enumerate(train_series):
                    entry: dict[str, float] = {"step": float(step), "train_loss": float(tr_val)}
                    if step < len(val_series):
                        entry["val_loss"] = float(val_series[step])
                    loss_history.append(entry)
                if train_series:
                    train_loss = float(train_series[-1])
                if val_series:
                    val_loss = float(val_series[-1])
        elif hasattr(estimator, "loss_curve_"):
            # MLPClassifier / MLPRegressor loss curve
            for step, tr_val in enumerate(estimator.loss_curve_):
                loss_history.append({"step": float(step), "train_loss": float(tr_val)})
            if estimator.loss_curve_:
                train_loss = float(estimator.loss_curve_[-1])

        return pipeline, loss_history, train_loss, val_loss

    def _extract_feature_report(self, pipeline: Pipeline) -> dict[str, Any]:
        feat_pipe = pipeline.named_steps.get("preprocessor")
        if feat_pipe is None:
            return {}
        prep = feat_pipe.named_steps.get("prep")
        selector = feat_pipe.named_steps.get("selector")
        dropped_raw = dict(getattr(getattr(prep, "col_filter_", None), "dropped_reasons_", {}))
        kept_raw = list(getattr(getattr(prep, "col_filter_", None), "kept_columns_", []))
        encoded_names: list[str] = []
        if prep is not None and hasattr(prep, "get_feature_names_out"):
            encoded_names = [str(n) for n in prep.get_feature_names_out()]
        selected_encoded: list[str] = encoded_names
        if selector is not None and hasattr(selector, "get_feature_names_out") and encoded_names:
            selected_encoded = [str(n) for n in selector.get_feature_names_out(encoded_names)]
        return {
            "raw_feature_count": len(self.feature_columns_),
            "kept_raw_features": kept_raw,
            "dropped_raw_features": dropped_raw,
            "encoded_feature_count": len(encoded_names),
            "selected_encoded_count": len(selected_encoded),
            "selected_encoded_features": selected_encoded[:60],
            "selection_method": self.config.feature_selection.method,
            "scaling_applied": prep._resolve_scaling() if prep is not None else "none",
        }

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        """Fit zero-leakage feature pipeline + estimator (with optional OOF CV + full refit)."""
        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)
        train_df = data_bundle.train

        self.feature_columns_ = self._select_raw_features(train_df)
        self.numeric_columns_ = [
            c
            for c in self.feature_columns_
            if pd.api.types.is_numeric_dtype(train_df[c])
            and not pd.api.types.is_bool_dtype(train_df[c])
        ]
        self.categorical_columns_ = [
            c for c in self.feature_columns_ if c not in set(self.numeric_columns_)
        ]

        X_train = train_df[self.feature_columns_]
        y_train = self._encode_target(train_df, fit=True)

        X_val: pd.DataFrame | None = None
        y_val: np.ndarray | None = None
        if data_bundle.val is not None and not data_bundle.val.empty:
            X_val = data_bundle.val[self.feature_columns_]
            y_val = self._encode_target(data_bundle.val, fit=False)

        start = time.perf_counter()
        cv_metrics: dict[str, float] = {}
        with VRAMTracker() as vram:
            if "cv_fold" in train_df.columns:
                cv_metrics = self._run_cross_validation(train_df, y_train, device=device)

            pipeline, loss_history, train_loss, val_loss = self._fit_single_pipeline(
                X_train,
                y_train,
                X_val=X_val,
                y_val=y_val,
                device=device,
            )
            self.pipeline_ = pipeline
            self.feature_selection_report_ = self._extract_feature_report(pipeline)
            if self.config.evaluation.ood_detection:
                self.ood_profile_ = fit_ood_profile(X_train, self.feature_columns_)

            # Automated binary decision-threshold tuning strictly on val split (if no CV tuned it)
            if (
                self.config.evaluation.optimize_threshold
                and self.config.task_type == "classification"
                and self.n_classes_ == 2
                and X_val is not None
                and y_val is not None
                and hasattr(pipeline, "predict_proba")
            ):
                with contextlib.suppress(Exception):
                    val_p = pipeline.predict_proba(X_val)[:, 1]
                    thr_metric = (
                        self.config.evaluation.threshold_metric
                        or self.config.evaluation.primary_metric
                    )
                    self.decision_threshold_, _ = optimize_binary_threshold(
                        y_val,
                        val_p,
                        metric=thr_metric,
                        cost_matrix=self.config.evaluation.cost_matrix,
                    )
        elapsed = round(time.perf_counter() - start, 4)

        metrics: dict[str, float] = {}
        if data_bundle.val is not None and not data_bundle.val.empty:
            val_metrics = self.evaluate(data_bundle, split="val")
            metrics.update(val_metrics)
            if val_loss is None:
                val_loss = val_metrics.get("log_loss", val_metrics.get("rmse"))
        elif cv_metrics:
            for key, val in cv_metrics.items():
                metrics[key.removeprefix("cv_")] = val
            if val_loss is None:
                val_loss = cv_metrics.get("cv_log_loss", cv_metrics.get("cv_rmse"))

        if data_bundle.test is not None and not data_bundle.test.empty:
            test_metrics = self.evaluate(data_bundle, split="test")
            for key, val in test_metrics.items():
                metrics[f"test_{key}"] = val

        if train_loss is None:
            train_metrics = self.evaluate(data_bundle, split="train")
            train_loss = train_metrics.get(
                "log_loss", train_metrics.get("rmse", train_metrics.get("hamming_loss"))
            )

        return TrainResult(
            adapter=self.config.adapter,
            model_id=self.config.model_id,
            run_id=self.config.run_id,
            train_loss=train_loss,
            val_loss=val_loss,
            metrics=metrics,
            cv_metrics=cv_metrics,
            peak_vram_mb=vram.peak_vram_mb,
            training_time_sec=elapsed,
            device_used=device,
            feature_names=self.feature_columns_,
            loss_history=loss_history,
        )

    def _run_cross_validation(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        *,
        device: str,
    ) -> dict[str, float]:
        is_ts = self.config.dataset.split_strategy == "time_series_split"
        raw_folds = sorted(train_df["cv_fold"].unique().tolist())
        folds = [f for f in raw_folds if f >= 0] if is_ts else raw_folds
        oof_preds = np.empty_like(y_train)
        oof_proba: np.ndarray | None = (
            np.zeros((len(train_df), self.n_classes_), dtype=float)
            if self.config.task_type == "classification" and self.n_classes_
            else None
        )

        tracker = get_active_progress()
        for fold_idx, fold in enumerate(folds, start=1):
            val_mask = (train_df["cv_fold"] == fold).to_numpy()
            tr_mask = (train_df["cv_fold"] < fold).to_numpy() if is_ts else ~val_mask
            X_f_tr = train_df.loc[tr_mask, self.feature_columns_]
            y_f_tr = y_train[tr_mask]
            X_f_val = train_df.loc[val_mask, self.feature_columns_]
            y_f_val = y_train[val_mask]

            if tracker is not None:
                tracker.log(f"[Stage 2] {self.config.adapter}: CV fold {fold_idx}/{len(folds)}...")
            fold_pipe, _, _, _ = self._fit_single_pipeline(
                X_f_tr,
                y_f_tr,
                X_val=X_f_val,
                y_val=y_f_val,
                device=device,
                live_label=f"CV Fold {fold_idx}/{len(folds)} round",
                record_curve=(fold_idx == len(folds)),
            )
            oof_preds[val_mask] = fold_pipe.predict(X_f_val)
            if oof_proba is not None and hasattr(fold_pipe, "predict_proba"):
                with contextlib.suppress(Exception):
                    probs = fold_pipe.predict_proba(X_f_val)
                    if probs.shape[1] == oof_proba.shape[1]:
                        oof_proba[val_mask] = probs

        if tracker is not None:
            tracker.log(f"[Stage 2] Refitting final {self.config.adapter} on full train split...")

        scored_mask = (
            (train_df["cv_fold"] >= 0).to_numpy() if is_ts else np.ones(len(train_df), dtype=bool)
        )
        if (
            self.config.evaluation.optimize_threshold
            and self.config.task_type == "classification"
            and self.n_classes_ == 2
            and oof_proba is not None
        ):
            thr_metric = (
                self.config.evaluation.threshold_metric or self.config.evaluation.primary_metric
            )
            self.decision_threshold_, _ = optimize_binary_threshold(
                y_train[scored_mask],
                oof_proba[scored_mask, 1],
                metric=thr_metric,
                cost_matrix=self.config.evaluation.cost_matrix,
            )
            oof_preds[scored_mask] = (oof_proba[scored_mask, 1] >= self.decision_threshold_).astype(
                oof_preds.dtype
            )

        raw = compute_tabular_metrics(
            y_true=y_train[scored_mask],
            y_pred=oof_preds[scored_mask],
            y_proba=oof_proba[scored_mask] if oof_proba is not None else None,
            task_type=self.config.task_type,
            n_classes=self.n_classes_,
            cost_matrix=self.config.evaluation.cost_matrix,
        )
        return {f"cv_{k}": v for k, v in raw.items()}

    def evaluate(self, data_bundle: DataBundle, split: str = "val") -> dict[str, float]:
        """Evaluate the fitted pipeline on the requested split."""
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.config.adapter} must be fitted before calling evaluate().")
        if split not in data_bundle.splits:
            raise KeyError(f"Split '{split}' not found in DataBundle.")

        df = data_bundle.splits[split]
        X = df[self.feature_columns_]
        y_true = self._encode_target(df, fit=False)
        y_proba: np.ndarray | None = None
        if self.config.task_type == "classification" and hasattr(self.pipeline_, "predict_proba"):
            with contextlib.suppress(Exception):
                y_proba = self.pipeline_.predict_proba(X)
        if (
            self.config.task_type == "classification"
            and self.n_classes_ == 2
            and y_proba is not None
            and self.decision_threshold_ != 0.5
        ):
            y_pred = (y_proba[:, 1] >= self.decision_threshold_).astype(int)
        else:
            y_pred = self.pipeline_.predict(X)
        return compute_tabular_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            task_type=self.config.task_type,
            n_classes=self.n_classes_,
            cost_matrix=self.config.evaluation.cost_matrix,
        )

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        """Run inference using the bundled train-only feature pipeline + estimator."""
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.config.adapter} must be fitted before calling predict().")

        X = df[self.feature_columns_]
        probs_arr: np.ndarray | None = None
        if self.config.task_type == "classification" and hasattr(self.pipeline_, "predict_proba"):
            with contextlib.suppress(Exception):
                probs_arr = self.pipeline_.predict_proba(X)
        if (
            self.config.task_type == "classification"
            and self.n_classes_ == 2
            and probs_arr is not None
            and self.decision_threshold_ != 0.5
        ):
            raw_preds = (probs_arr[:, 1] >= self.decision_threshold_).astype(int)
        else:
            raw_preds = self.pipeline_.predict(X)

        if self.config.task_type == "multilabel_classification":
            arr = np.asarray(raw_preds, dtype=int)
            decoded = [
                [
                    self.multilabel_classes_[j]
                    for j in range(len(self.multilabel_classes_))
                    if row[j] == 1
                ]
                for row in arr
            ]
            probabilities: list[Any] | None = None
            if hasattr(self.pipeline_, "predict_proba"):
                with contextlib.suppress(Exception):
                    raw_p = self.pipeline_.predict_proba(X)
                    if isinstance(raw_p, list):
                        # MultiOutputClassifier returns list of (n_samples, 2) arrays
                        pos_probs = np.column_stack(
                            [p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in raw_p]
                        )
                        probabilities = pos_probs.tolist()
            return {
                "predictions": decoded,
                "probabilities": probabilities,
                "classes": self.multilabel_classes_,
            }

        if self.label_encoder_ is not None:
            decoded_preds = self.label_encoder_.inverse_transform(raw_preds).tolist()
            classes = self.label_encoder_.classes_.tolist()
        else:
            decoded_preds = np.asarray(raw_preds, dtype=float).tolist()
            classes = None

        probs_out: list[list[float]] | None = None
        if self.config.task_type == "classification" and hasattr(self.pipeline_, "predict_proba"):
            with contextlib.suppress(Exception):
                probs_out = self.pipeline_.predict_proba(X).tolist()

        return {
            "predictions": decoded_preds,
            "probabilities": probs_out,
            "classes": classes,
        }

    def export(self, output_dir: Path) -> Path:
        """Persist bundled feature pipeline + estimator (joblib) and adapter metadata."""
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.config.adapter} must be fitted before calling export().")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "model.joblib"
        classes = (
            self.multilabel_classes_
            if self.config.task_type == "multilabel_classification"
            else (self.label_encoder_.classes_.tolist() if self.label_encoder_ else None)
        )
        bundle = {
            "pipeline": self.pipeline_,
            "label_encoder": self.label_encoder_,
            "mlb": self.mlb_,
            "multilabel_classes": self.multilabel_classes_,
            "feature_columns": self.feature_columns_,
            "numeric_columns": self.numeric_columns_,
            "categorical_columns": self.categorical_columns_,
            "target_column": self.config.dataset.target_column,
            "target_columns": self.config.dataset.target_columns,
            "classes": classes,
            "adapter": self.config.adapter,
            "model_id": self.config.model_id,
            "run_id": self.config.run_id,
            "task_type": self.config.task_type,
            "feature_selection_report": self.feature_selection_report_,
            "decision_threshold": self.decision_threshold_,
            "calibration": self.config.evaluation.calibration,
            "ood_profile": self.ood_profile_,
        }
        joblib.dump(bundle, model_path)

        meta_path = out / "model_metadata.json"
        meta_path.write_text(
            json.dumps(
                {
                    "adapter": self.config.adapter,
                    "canonical_adapter": canonical_adapter_name(self.config.adapter),
                    "model_id": self.config.model_id,
                    "run_id": self.config.run_id,
                    "task_type": self.config.task_type,
                    "feature_columns": self.feature_columns_,
                    "numeric_columns": self.numeric_columns_,
                    "categorical_columns": self.categorical_columns_,
                    "target_column": self.config.dataset.target_column,
                    "target_columns": self.config.dataset.target_columns,
                    "classes": classes,
                    "feature_selection_report": self.feature_selection_report_,
                    "decision_threshold": self.decision_threshold_,
                    "calibration": self.config.evaluation.calibration,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path


# Register all 12 tabular model families (+ legacy lightgbm_clf alias)
for _adapter_key in (
    "linear",
    "naive_bayes",
    "knn",
    "svm",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "xgboost",
    "lightgbm",
    "lightgbm_clf",
    "catboost",
    "mlp",
    "custom",
):
    register_trainer(_adapter_key, TabularTrainer)
