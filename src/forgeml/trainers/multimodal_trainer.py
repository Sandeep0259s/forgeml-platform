"""Unified Multimodal Fusion trainer combining Tabular + Free-Text + Vision features (v2.3)."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from forgeml.config import RunConfig
from forgeml.data.features import build_feature_pipeline
from forgeml.trainers.base import (
    BaseTrainer,
    DataBundle,
    TrainResult,
    VRAMTracker,
    resolve_device,
    set_global_seed,
)
from forgeml.trainers.registry import register_trainer
from forgeml.trainers.tabular_trainer import (
    build_tabular_estimator,
    compute_tabular_metrics,
    fit_ood_profile,
)
from forgeml.trainers.vision_trainer import ImageFeatureExtractor


class MultimodalFeatureFuser(BaseEstimator, TransformerMixin):
    """Fuses Tabular+Text zero-leakage pipeline with Vision embeddings into one dense matrix."""

    def __init__(
        self,
        *,
        tab_text_cols: list[str],
        image_col: str | None,
        tab_pipeline: Pipeline | None,
        vision_extractor: ImageFeatureExtractor | None,
    ) -> None:
        self.tab_text_cols = tab_text_cols
        self.image_col = image_col
        self.tab_pipeline = tab_pipeline
        self.vision_extractor = vision_extractor

    def fit(self, X: pd.DataFrame, y: Any = None) -> MultimodalFeatureFuser:
        self.out_names_: list[str] = []
        if self.tab_pipeline is not None and self.tab_text_cols:
            self.tab_pipeline.fit(X[self.tab_text_cols], y)
            if hasattr(self.tab_pipeline, "get_feature_names_out"):
                with contextlib.suppress(Exception):
                    self.out_names_.extend(
                        [str(n) for n in self.tab_pipeline.get_feature_names_out()]
                    )
        if self.vision_extractor is not None and self.image_col and self.image_col in X.columns:
            self.vision_extractor.fit(X[[self.image_col]], y)
            self.out_names_.extend(
                [str(n) for n in self.vision_extractor.get_feature_names_out([self.image_col])]
            )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        blocks: list[np.ndarray] = []
        if self.tab_pipeline is not None and self.tab_text_cols:
            blocks.append(
                np.asarray(self.tab_pipeline.transform(X[self.tab_text_cols]), dtype=float)
            )
        if self.vision_extractor is not None and self.image_col and self.image_col in X.columns:
            blocks.append(
                np.asarray(self.vision_extractor.transform(X[[self.image_col]]), dtype=float)
            )
        return np.hstack(blocks) if blocks else np.zeros((len(X), 0), dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.out_names_, dtype=object)


@register_trainer("multimodal_fusion")
class MultimodalFusionTrainer(BaseTrainer):
    """Unified Tabular + Free-Text/Multilingual + Vision multimodal fusion trainer."""

    adapter_name: str = "multimodal_fusion"

    def __init__(self, config: RunConfig) -> None:
        super().__init__(config)
        self.pipeline_: Pipeline | None = None
        self.label_encoder_: LabelEncoder | None = None
        self.feature_columns_: list[str] = []
        self.image_column_: str | None = None
        self.n_classes_: int | None = None
        self.ood_profile_: dict[str, Any] = {}

    def _is_regression(self) -> bool:
        return self.config.task_type in {"regression", "multimodal_regression", "image_regression"}

    def _resolve_head_adapter(self) -> str:
        requested = str(self.config.hyperparameters.get("head_adapter", "lightgbm"))
        if requested == "lightgbm":
            try:
                import lightgbm  # noqa: F401
            except ImportError:
                return "gradient_boosting"
        elif requested == "xgboost":
            try:
                import xgboost  # noqa: F401
            except ImportError:
                return "gradient_boosting"
        elif requested == "catboost":
            try:
                import catboost  # noqa: F401
            except ImportError:
                return "gradient_boosting"
        return requested

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)
        train_df = data_bundle.train
        ds = self.config.dataset
        tcol = ds.target_column
        if not tcol or tcol not in train_df.columns:
            raise ValueError("multimodal_fusion requires dataset.target_column.")

        excluded = {c for c in (tcol, ds.group_column, "cv_fold", *ds.target_columns) if c}
        self.feature_columns_ = [str(c) for c in train_df.columns if c not in excluded]
        self.image_column_ = ds.image_column
        if self.image_column_ is None:
            for cand in ("image_path", "image", "img_path"):
                if cand in self.feature_columns_:
                    self.image_column_ = cand
                    break

        tab_text_cols = [c for c in self.feature_columns_ if c != self.image_column_]
        is_reg = self._is_regression()
        if is_reg:
            y_train = train_df[tcol].to_numpy(dtype=float)
            self.n_classes_ = None
        else:
            self.label_encoder_ = LabelEncoder()
            y_train = self.label_encoder_.fit_transform(train_df[tcol].to_numpy())
            self.n_classes_ = len(self.label_encoder_.classes_)

        head_adapter = self._resolve_head_adapter()
        tab_pipe = (
            build_feature_pipeline(
                cleaning=self.config.cleaning,
                feature_engineering=self.config.feature_engineering,
                feature_selection=self.config.feature_selection,
                adapter_name=head_adapter,
                task_type="regression" if is_reg else "classification",
                seed=self.config.seed,
            )
            if tab_text_cols
            else None
        )
        hp = dict(self.config.hyperparameters)
        vision_ext = (
            ImageFeatureExtractor(
                backbone=str(hp.get("backbone", "resnet18")),
                pretrained=bool(hp.get("pretrained", True)),
                svd_components=int(hp.get("image_svd_components", 32)),
                batch_size=int(hp.get("batch_size", 32)),
                device=device,
                seed=self.config.seed,
            )
            if self.image_column_
            else None
        )

        fuser = MultimodalFeatureFuser(
            tab_text_cols=tab_text_cols,
            image_col=self.image_column_,
            tab_pipeline=tab_pipe,
            vision_extractor=vision_ext,
        )
        head_hp = dict(hp.get("head_params") or {})
        head_cfg = self.config.model_copy(
            update={
                "adapter": head_adapter,
                "task_type": "regression" if is_reg else "classification",
                "hyperparameters": head_hp,
            }
        )
        estimator = build_tabular_estimator(
            head_cfg,
            n_classes=self.n_classes_,
            device=device,
            n_rows=len(train_df),
        )

        start = time.perf_counter()
        with VRAMTracker() as vram:
            X_fused = fuser.fit_transform(train_df[self.feature_columns_], y_train)
            estimator.fit(X_fused, y_train)
            if hasattr(estimator, "callbacks") and estimator.callbacks:
                with contextlib.suppress(Exception):
                    estimator.set_params(callbacks=None)
            self.pipeline_ = Pipeline([("preprocessor", fuser), ("estimator", estimator)])
            if self.config.evaluation.ood_detection and tab_text_cols:
                self.ood_profile_ = fit_ood_profile(train_df[tab_text_cols], tab_text_cols)
        elapsed = round(time.perf_counter() - start, 4)

        eval_split = "val" if data_bundle.val is not None and not data_bundle.val.empty else "train"
        metrics = self.evaluate(data_bundle, split=eval_split)
        if data_bundle.test is not None and not data_bundle.test.empty:
            for k, v in self.evaluate(data_bundle, split="test").items():
                metrics[f"test_{k}"] = v

        return TrainResult(
            adapter=self.config.adapter,
            model_id=self.config.model_id,
            run_id=self.config.run_id,
            metrics=metrics,
            peak_vram_mb=vram.peak_vram_mb,
            training_time_sec=elapsed,
            device_used=device,
            feature_names=self.feature_columns_,
        )

    def evaluate(self, data_bundle: DataBundle, split: str = "val") -> dict[str, float]:
        if self.pipeline_ is None:
            raise RuntimeError("multimodal_fusion must be fitted before evaluate().")
        df = data_bundle.splits[split]
        tcol = self.config.dataset.target_column
        assert tcol is not None
        is_reg = self._is_regression()
        X = df[self.feature_columns_]
        y_true = (
            df[tcol].to_numpy(dtype=float)
            if is_reg or self.label_encoder_ is None
            else self.label_encoder_.transform(df[tcol].to_numpy())
        )
        y_pred = self.pipeline_.predict(X)
        y_proba = None
        if not is_reg and hasattr(self.pipeline_, "predict_proba"):
            with contextlib.suppress(Exception):
                y_proba = self.pipeline_.predict_proba(X)
        return compute_tabular_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            task_type="regression" if is_reg else "classification",
            n_classes=self.n_classes_,
            cost_matrix=self.config.evaluation.cost_matrix,
        )

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        if self.pipeline_ is None:
            raise RuntimeError("multimodal_fusion must be fitted before predict().")
        X = df[self.feature_columns_]
        raw = self.pipeline_.predict(X)
        if self.label_encoder_ is not None:
            preds = self.label_encoder_.inverse_transform(raw).tolist()
            probs = (
                self.pipeline_.predict_proba(X).tolist()
                if hasattr(self.pipeline_, "predict_proba")
                else None
            )
            return {
                "predictions": preds,
                "probabilities": probs,
                "classes": self.label_encoder_.classes_.tolist(),
            }
        return {"predictions": np.asarray(raw, dtype=float).tolist()}

    def export(self, output_dir: Path) -> Path:
        if self.pipeline_ is None:
            raise RuntimeError("multimodal_fusion must be fitted before export().")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "model.joblib"
        classes = self.label_encoder_.classes_.tolist() if self.label_encoder_ is not None else None
        bundle = {
            "pipeline": self.pipeline_,
            "label_encoder": self.label_encoder_,
            "feature_columns": self.feature_columns_,
            "image_column": self.image_column_,
            "backbone": str(self.config.hyperparameters.get("backbone", "resnet18")),
            "target_column": self.config.dataset.target_column,
            "classes": classes,
            "adapter": self.config.adapter,
            "model_id": self.config.model_id,
            "run_id": self.config.run_id,
            "task_type": self.config.task_type,
            "ood_profile": self.ood_profile_,
        }
        joblib.dump(bundle, model_path)
        (out / "model_metadata.json").write_text(
            json.dumps(
                {
                    "adapter": self.config.adapter,
                    "model_id": self.config.model_id,
                    "run_id": self.config.run_id,
                    "task_type": self.config.task_type,
                    "feature_columns": self.feature_columns_,
                    "image_column": self.image_column_,
                    "classes": classes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
