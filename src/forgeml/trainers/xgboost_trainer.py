"""Tabular XGBoost adapter with leak-free bundled preprocessor (Iteration 3)."""

from __future__ import annotations

import contextlib
import inspect
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from forgeml.config import CleaningConfig, RunConfig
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


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to train-split IQR bounds (fit strictly on train)."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> IQRClipper:
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)


def _select_feature_columns(df: pd.DataFrame, config: RunConfig) -> tuple[list[str], list[str]]:
    excluded = {
        c for c in (config.dataset.target_column, config.dataset.group_column, "cv_fold") if c
    }
    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns left after excluding target/group/cv_fold columns.")

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_tabular_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    cleaning: CleaningConfig,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer fit strictly on the training split."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, Any]] = []
        if cleaning.clip_outliers_iqr:
            num_steps.append(("iqr_clip", IQRClipper()))
        if cleaning.missing_strategy in {"median", "mean", "most_frequent"}:
            num_steps.append(("imputer", SimpleImputer(strategy=cleaning.missing_strategy)))
        if num_steps:
            transformers.append(("num", Pipeline(num_steps), numeric_cols))
        else:
            transformers.append(("num", "passthrough", numeric_cols))

    if categorical_cols:
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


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


def _default_xgboost_factory(
    config: RunConfig,
    *,
    n_classes: int | None,
    device: str,
    live_label: str = "Boosting round",
    record_curve: bool = True,
) -> Any:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for the 'xgboost_clf' adapter. "
            "Install it in your ml environment via: pip install -e '.[tabular]'"
        ) from exc

    hparams = dict(config.hyperparameters)
    hparams.setdefault("random_state", config.seed)
    hparams.setdefault("n_jobs", -1)
    if device == "cuda" and "device" not in hparams:
        hparams.setdefault("tree_method", "hist")
        hparams["device"] = "cuda"

    total_rounds = int(hparams.get("n_estimators", 100))
    cb = _build_xgb_live_callback(
        xgb,
        total_rounds=total_rounds,
        label_prefix=live_label,
        record_curve=record_curve,
    )
    if cb is not None:
        existing_cbs = list(hparams.get("callbacks") or [])
        existing_cbs.append(cb)
        hparams["callbacks"] = existing_cbs

    if config.task_type == "regression":
        hparams.setdefault("eval_metric", "rmse")
        return xgb.XGBRegressor(**hparams)

    if n_classes is not None and n_classes > 2:
        hparams.setdefault("eval_metric", "mlogloss")
    else:
        hparams.setdefault("eval_metric", "logloss")
    return xgb.XGBClassifier(**hparams)


def _compute_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    task_type: str,
    n_classes: int | None,
) -> dict[str, float]:
    if task_type == "regression":
        return {
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_proba is not None:
        labels = list(range(n_classes)) if n_classes else None
        with contextlib.suppress(ValueError):
            metrics["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
        if n_classes == 2 and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            pos_prob = y_proba[:, 1]
            with contextlib.suppress(ValueError):
                metrics["roc_auc"] = float(roc_auc_score(y_true, pos_prob))
                metrics["pr_auc"] = float(average_precision_score(y_true, pos_prob))
    return metrics


@register_trainer("xgboost_clf")
class XGBoostTrainer(BaseTrainer):
    """Tabular XGBoost adapter bundling train-only preprocessing and CV/eval tracking."""

    adapter_name = "xgboost_clf"

    def __init__(
        self,
        config: RunConfig,
        *,
        estimator_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(config)
        self._estimator_factory = estimator_factory or _default_xgboost_factory
        self.pipeline_: Pipeline | None = None
        self.label_encoder_: LabelEncoder | None = None
        self.feature_columns_: list[str] = []
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.n_classes_: int | None = None

    def _encode_target(self, y: pd.Series, *, fit: bool) -> np.ndarray:
        if self.config.task_type == "regression":
            return y.to_numpy(dtype=float)
        if fit:
            self.label_encoder_ = LabelEncoder()
            encoded = self.label_encoder_.fit_transform(y.to_numpy())
            self.n_classes_ = len(self.label_encoder_.classes_)
            return encoded
        if self.label_encoder_ is None:
            raise RuntimeError("LabelEncoder has not been fitted yet.")
        return self.label_encoder_.transform(y.to_numpy())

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
        preprocessor = build_tabular_preprocessor(
            self.numeric_columns_,
            self.categorical_columns_,
            self.config.cleaning,
        )
        X_train_t = preprocessor.fit_transform(X_train)
        factory_sig = inspect.signature(self._estimator_factory)
        factory_kwargs: dict[str, Any] = {"n_classes": self.n_classes_, "device": device}
        if "live_label" in factory_sig.parameters:
            factory_kwargs["live_label"] = live_label
        if "record_curve" in factory_sig.parameters:
            factory_kwargs["record_curve"] = record_curve
        estimator = self._estimator_factory(self.config, **factory_kwargs)

        fit_kwargs: dict[str, Any] = {}
        fit_sig = inspect.signature(estimator.fit)
        if "eval_set" in fit_sig.parameters:
            eval_set: list[tuple[Any, np.ndarray]] = [(X_train_t, y_train)]
            if X_val is not None and y_val is not None:
                X_val_t = preprocessor.transform(X_val)
                eval_set.append((X_val_t, y_val))
            fit_kwargs["eval_set"] = eval_set
            if "verbose" in fit_sig.parameters:
                fit_kwargs["verbose"] = False

        estimator.fit(X_train_t, y_train, **fit_kwargs)
        # Strip transient live-progress callbacks so exported model.joblib stays cleanly picklable
        if hasattr(estimator, "callbacks") and estimator.callbacks:
            estimator.set_params(callbacks=None)
        pipeline = Pipeline([("preprocessor", preprocessor), ("estimator", estimator)])

        loss_history: list[dict[str, float]] = []
        train_loss: float | None = None
        val_loss: float | None = None
        if hasattr(estimator, "evals_result"):
            try:
                evals = estimator.evals_result()
            except Exception:
                evals = {}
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

        return pipeline, loss_history, train_loss, val_loss

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        """Fit preprocessor + XGBoost (with optional OOF CV + full-train refit) and log metrics."""
        target_col = self.config.dataset.target_column
        if not target_col:
            raise ValueError("dataset.target_column is required for XGBoostTrainer.")

        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)
        train_df = data_bundle.train

        self.numeric_columns_, self.categorical_columns_ = _select_feature_columns(
            train_df, self.config
        )
        self.feature_columns_ = self.numeric_columns_ + self.categorical_columns_

        X_train = train_df[self.feature_columns_]
        y_train = self._encode_target(train_df[target_col], fit=True)

        X_val: pd.DataFrame | None = None
        y_val: np.ndarray | None = None
        if data_bundle.val is not None and not data_bundle.val.empty:
            X_val = data_bundle.val[self.feature_columns_]
            y_val = self._encode_target(data_bundle.val[target_col], fit=False)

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
        elapsed = round(time.perf_counter() - start, 4)

        metrics: dict[str, float] = {}
        if data_bundle.val is not None and not data_bundle.val.empty:
            val_metrics = self.evaluate(data_bundle, split="val")
            metrics.update(val_metrics)
            if val_loss is None and "log_loss" in val_metrics:
                val_loss = val_metrics["log_loss"]
            elif val_loss is None and "rmse" in val_metrics:
                val_loss = val_metrics["rmse"]
        elif cv_metrics:
            # Expose CV out-of-fold metrics as primary eval metrics when no separate val split
            for key, val in cv_metrics.items():
                metrics[key.removeprefix("cv_")] = val
            if val_loss is None and "cv_log_loss" in cv_metrics:
                val_loss = cv_metrics["cv_log_loss"]

        if data_bundle.test is not None and not data_bundle.test.empty:
            test_metrics = self.evaluate(data_bundle, split="test")
            for key, val in test_metrics.items():
                metrics[f"test_{key}"] = val

        if train_loss is None:
            train_metrics = self.evaluate(data_bundle, split="train")
            train_loss = train_metrics.get("log_loss", train_metrics.get("rmse"))

        return TrainResult(
            adapter=self.adapter_name,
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
        folds = sorted(train_df["cv_fold"].unique().tolist())
        oof_preds = np.empty(len(train_df), dtype=y_train.dtype)
        oof_proba: np.ndarray | None = (
            np.zeros((len(train_df), self.n_classes_), dtype=float)
            if self.config.task_type != "regression" and self.n_classes_
            else None
        )

        tracker = get_active_progress()
        for fold_idx, fold in enumerate(folds, start=1):
            val_mask = (train_df["cv_fold"] == fold).to_numpy()
            tr_mask = ~val_mask
            X_f_tr = train_df.loc[tr_mask, self.feature_columns_]
            y_f_tr = y_train[tr_mask]
            X_f_val = train_df.loc[val_mask, self.feature_columns_]
            y_f_val = y_train[val_mask]

            if tracker is not None:
                tracker.log(f"[Stage 2] Training CV fold {fold_idx}/{len(folds)}...")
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
                oof_proba[val_mask] = fold_pipe.predict_proba(X_f_val)

        if tracker is not None:
            tracker.log("[Stage 2] Refitting final XGBoost model on full training split...")

        raw = _compute_metrics(
            y_true=y_train,
            y_pred=oof_preds,
            y_proba=oof_proba,
            task_type=self.config.task_type,
            n_classes=self.n_classes_,
        )
        return {f"cv_{k}": v for k, v in raw.items()}

    def evaluate(self, data_bundle: DataBundle, split: str = "val") -> dict[str, float]:
        """Evaluate the fitted pipeline on the requested split."""
        if self.pipeline_ is None:
            raise RuntimeError("XGBoostTrainer must be fitted before calling evaluate().")
        if split not in data_bundle.splits:
            raise KeyError(f"Split '{split}' not found in DataBundle.")

        df = data_bundle.splits[split]
        target_col = self.config.dataset.target_column
        if not target_col:
            raise ValueError("dataset.target_column is required for evaluation.")

        X = df[self.feature_columns_]
        y_true = self._encode_target(df[target_col], fit=False)
        y_pred = self.pipeline_.predict(X)
        y_proba = (
            self.pipeline_.predict_proba(X)
            if self.config.task_type != "regression" and hasattr(self.pipeline_, "predict_proba")
            else None
        )
        return _compute_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            task_type=self.config.task_type,
            n_classes=self.n_classes_,
        )

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        """Run inference using the bundled preprocessor + estimator."""
        if self.pipeline_ is None:
            raise RuntimeError("XGBoostTrainer must be fitted before calling predict().")

        X = df[self.feature_columns_]
        raw_preds = self.pipeline_.predict(X)
        if self.label_encoder_ is not None:
            decoded_preds = self.label_encoder_.inverse_transform(raw_preds).tolist()
            classes = self.label_encoder_.classes_.tolist()
        else:
            decoded_preds = np.asarray(raw_preds, dtype=float).tolist()
            classes = None

        probabilities: list[list[float]] | None = None
        if self.config.task_type != "regression" and hasattr(self.pipeline_, "predict_proba"):
            probabilities = self.pipeline_.predict_proba(X).tolist()

        return {
            "predictions": decoded_preds,
            "probabilities": probabilities,
            "classes": classes,
        }

    def export(self, output_dir: Path) -> Path:
        """Persist bundled preprocessor + estimator (joblib) and adapter metadata."""
        if self.pipeline_ is None:
            raise RuntimeError("XGBoostTrainer must be fitted before calling export().")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "model.joblib"
        bundle = {
            "pipeline": self.pipeline_,
            "label_encoder": self.label_encoder_,
            "feature_columns": self.feature_columns_,
            "numeric_columns": self.numeric_columns_,
            "categorical_columns": self.categorical_columns_,
            "target_column": self.config.dataset.target_column,
            "classes": self.label_encoder_.classes_.tolist() if self.label_encoder_ else None,
            "adapter": self.adapter_name,
            "model_id": self.config.model_id,
            "run_id": self.config.run_id,
            "task_type": self.config.task_type,
        }
        joblib.dump(bundle, model_path)

        meta_path = out / "model_metadata.json"
        meta_path.write_text(
            json.dumps(
                {
                    "adapter": self.adapter_name,
                    "model_id": self.config.model_id,
                    "run_id": self.config.run_id,
                    "task_type": self.config.task_type,
                    "feature_columns": self.feature_columns_,
                    "numeric_columns": self.numeric_columns_,
                    "categorical_columns": self.categorical_columns_,
                    "target_column": self.config.dataset.target_column,
                    "classes": bundle["classes"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
