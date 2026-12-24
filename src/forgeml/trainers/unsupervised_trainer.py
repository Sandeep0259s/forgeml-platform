"""Unsupervised Anomaly Detection and Clustering trainers (ForgeML v2.2)."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from forgeml.config import ANOMALY_ADAPTERS, CLUSTERING_ADAPTERS, RunConfig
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
from forgeml.trainers.tabular_trainer import fit_ood_profile


class TabularAutoencoderDetector(BaseEstimator):
    """Lightweight PyTorch (or SVD-fallback) reconstruction-error anomaly detector."""

    def __init__(
        self,
        hidden_dim: int = 32,
        latent_dim: int = 8,
        epochs: int = 25,
        lr: float = 1e-3,
        contamination: float = 0.05,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.contamination = contamination
        self.seed = seed
        self.device = device

    def fit(self, X: Any, y: Any = None) -> TabularAutoencoderDetector:
        arr = np.asarray(X, dtype=np.float32)
        n_samples, n_features = arr.shape
        self.mean_ = arr.mean(axis=0)
        self.std_ = np.where(arr.std(axis=0) > 1e-6, arr.std(axis=0), 1.0)
        Xn = (arr - self.mean_) / self.std_

        self._use_torch = False
        try:
            import torch
            import torch.nn as nn

            torch.manual_seed(self.seed)
            dev = (
                "cuda" if (self.device in {"auto", "cuda"} and torch.cuda.is_available()) else "cpu"
            )
            h = max(4, min(self.hidden_dim, n_features * 2))
            z = max(2, min(self.latent_dim, max(2, n_features // 2)))
            net = nn.Sequential(
                nn.Linear(n_features, h),
                nn.ReLU(),
                nn.Linear(h, z),
                nn.ReLU(),
                nn.Linear(z, h),
                nn.ReLU(),
                nn.Linear(h, n_features),
            ).to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr)
            loss_fn = nn.MSELoss()
            tensor_x = torch.from_numpy(Xn).to(dev)
            batch = min(256, max(16, n_samples))
            net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n_samples, device=dev)
                for start in range(0, n_samples, batch):
                    xb = tensor_x[perm[start : start + batch]]
                    opt.zero_grad()
                    loss = loss_fn(net(xb), xb)
                    loss.backward()
                    opt.step()
            net.eval()
            # Export pure numpy weights so joblib.dump works across CPU/GPU without Torch issues
            self.weights_: list[tuple[np.ndarray, np.ndarray]] = []
            for layer in net:
                if isinstance(layer, nn.Linear):
                    self.weights_.append(
                        (
                            layer.weight.detach().cpu().numpy().astype(np.float32),
                            layer.bias.detach().cpu().numpy().astype(np.float32),
                        )
                    )
            self._use_torch = True
        except Exception:
            # Robust PCA reconstruction fallback when torch isn't installed:
            # Trim extreme points by median/MAD distance so outliers cannot hijack PCs.
            med = np.median(Xn, axis=0)
            mad = np.median(np.abs(Xn - med), axis=0)
            mad = np.where(mad > 1e-6, mad, 1.0)
            dist = np.linalg.norm((Xn - med) / mad, axis=1)
            keep_n = max(4, int(len(Xn) * max(0.5, 1.0 - max(self.contamination, 0.1))))
            inliers = Xn[np.argsort(dist)[:keep_n]]
            self.fallback_med_ = med.astype(np.float32)
            self.fallback_mad_ = mad.astype(np.float32)
            k = max(1, min(self.latent_dim, max(1, n_features // 2), n_features - 1, keep_n - 1))
            _, _, vt = np.linalg.svd(inliers - med, full_matrices=False)
            self.components_ = vt[:k].astype(np.float32)

        train_err = self.anomaly_score(arr)
        q = float(np.clip(1.0 - self.contamination, 0.5, 0.999))
        self.threshold_ = float(np.quantile(train_err, q))
        self.is_fitted_ = True
        return self

    def _forward_numpy(self, Xn: np.ndarray) -> np.ndarray:
        if self._use_torch:
            h = Xn
            for idx, (w, b) in enumerate(self.weights_):
                h = h @ w.T + b
                if idx < len(self.weights_) - 1:
                    h = np.maximum(h, 0.0)
            return h
        centered = Xn - self.fallback_med_
        return self.fallback_med_ + (centered @ self.components_.T) @ self.components_

    def anomaly_score(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        Xn = (arr - self.mean_) / self.std_
        recon = self._forward_numpy(Xn)
        mse = np.mean((Xn - recon) ** 2, axis=1).astype(float)
        if not self._use_torch:
            # Include robust radial distance so far outliers along a PC are still flagged
            radial = np.mean(((Xn - self.fallback_med_) / self.fallback_mad_) ** 2, axis=1)
            return (mse + 0.1 * radial).astype(float)
        return mse

    def predict(self, X: Any) -> np.ndarray:
        scores = self.anomaly_score(X)
        return np.where(scores >= self.threshold_, -1, 1)


class CentroidServingHDBSCAN(BaseEstimator):
    """HDBSCAN wrapper that assigns unseen serving samples to the nearest learned cluster."""

    def __init__(self, min_cluster_size: int = 10, min_samples: int | None = None) -> None:
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples

    def fit(self, X: Any, y: Any = None) -> CentroidServingHDBSCAN:
        arr = np.asarray(X, dtype=float)
        eff_mcs = max(2, min(self.min_cluster_size, max(2, len(arr) // 5)))
        self.model_ = HDBSCAN(min_cluster_size=eff_mcs, min_samples=self.min_samples)
        self.labels_ = self.model_.fit_predict(arr)
        unique_clusters = sorted(int(c) for c in np.unique(self.labels_) if c >= 0)
        self.cluster_ids_ = unique_clusters
        if unique_clusters:
            self.centroids_ = np.vstack(
                [arr[self.labels_ == c].mean(axis=0) for c in unique_clusters]
            )
        else:
            self.centroids_ = np.zeros((0, arr.shape[1]), dtype=float)
        self.is_fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if not self.cluster_ids_:
            return np.full(len(arr), -1, dtype=int)
        dists = np.linalg.norm(arr[:, None, :] - self.centroids_[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        return np.asarray([self.cluster_ids_[i] for i in nearest], dtype=int)


def _anomaly_scores(estimator: Any, X_t: np.ndarray) -> np.ndarray:
    """Return higher-is-more-anomalous continuous scores across all anomaly adapters."""
    if hasattr(estimator, "anomaly_score"):
        return np.asarray(estimator.anomaly_score(X_t), dtype=float)
    if hasattr(estimator, "score_samples"):
        return -np.asarray(estimator.score_samples(X_t), dtype=float)
    if hasattr(estimator, "decision_function"):
        return -np.asarray(estimator.decision_function(X_t), dtype=float)
    return np.zeros(len(X_t), dtype=float)


def compute_anomaly_metrics(
    *,
    raw_preds: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute unsupervised anomaly stats + supervised PR/ROC/F1 if optional labels exist."""
    is_anom = (np.asarray(raw_preds, dtype=int) == -1).astype(int)
    metrics: dict[str, float] = {
        "anomaly_rate": round(float(np.mean(is_anom)), 6),
        "mean_anomaly_score": round(float(np.mean(scores)), 6),
        "p95_anomaly_score": round(float(np.percentile(scores, 95)), 6),
    }
    if y_true is not None:
        yt = np.asarray(y_true, dtype=int)
        if len(np.unique(yt)) >= 2:
            metrics["f1_macro"] = float(f1_score(yt, is_anom, average="macro", zero_division=0))
            metrics["f0_5"] = float(fbeta_score(yt, is_anom, beta=0.5, zero_division=0))
            metrics["f2"] = float(fbeta_score(yt, is_anom, beta=2.0, zero_division=0))
            with contextlib.suppress(ValueError):
                metrics["roc_auc"] = float(roc_auc_score(yt, scores))
                metrics["pr_auc"] = float(average_precision_score(yt, scores))
    return metrics


def compute_clustering_metrics(X_t: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute clustering quality metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin)."""
    lbl = np.asarray(labels, dtype=int)
    valid_mask = lbl >= 0
    unique_valid = np.unique(lbl[valid_mask]) if np.any(valid_mask) else np.array([])
    metrics: dict[str, float] = {
        "n_clusters_found": float(len(unique_valid)),
        "noise_ratio": round(float(np.mean(~valid_mask)), 6),
        "silhouette_score": -1.0,
    }
    if len(unique_valid) >= 2 and int(np.sum(valid_mask)) > len(unique_valid):
        Xv = X_t[valid_mask]
        lv = lbl[valid_mask]
        # Subsample silhouette computation above 5,000 rows for speed
        if len(Xv) > 5_000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(Xv), size=5_000, replace=False)
            Xv_s, lv_s = Xv[idx], lv[idx]
        else:
            Xv_s, lv_s = Xv, lv
        with contextlib.suppress(Exception):
            metrics["silhouette_score"] = float(silhouette_score(Xv_s, lv_s))
            metrics["calinski_harabasz"] = float(calinski_harabasz_score(Xv, lv))
            metrics["davies_bouldin"] = float(davies_bouldin_score(Xv, lv))
    return metrics


class UnsupervisedTrainer(BaseTrainer):
    """Unified trainer for anomaly_detection and clustering adapters."""

    adapter_name: str = "unsupervised"

    def __init__(self, config: RunConfig) -> None:
        super().__init__(config)
        self.adapter_name = config.adapter
        self.pipeline_: Pipeline | None = None
        self.feature_columns_: list[str] = []
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.ood_profile_: dict[str, Any] = {}

    def _select_features(self, df: pd.DataFrame) -> list[str]:
        ds = self.config.dataset
        excluded = {
            c for c in (ds.target_column, ds.group_column, "cv_fold", *ds.target_columns) if c
        }
        cols = [str(c) for c in df.columns if c not in excluded]
        if not cols:
            raise ValueError("No feature columns available for unsupervised training.")
        return cols

    def _build_estimator(self, device: str) -> Any:
        hp = dict(self.config.hyperparameters)
        seed = self.config.seed
        ad = self.config.adapter

        if ad == "isolation_forest":
            return IsolationForest(
                n_estimators=int(hp.get("n_estimators", 200)),
                contamination=hp.get("contamination", "auto"),
                random_state=seed,
                n_jobs=-1,
            )
        if ad == "lof":
            return LocalOutlierFactor(
                n_neighbors=int(hp.get("n_neighbors", 20)),
                contamination=hp.get("contamination", "auto"),
                novelty=True,
                n_jobs=-1,
            )
        if ad == "one_class_svm":
            return OneClassSVM(
                nu=float(hp.get("nu", 0.05)),
                kernel=str(hp.get("kernel", "rbf")),
                gamma=hp.get("gamma", "scale"),
            )
        if ad == "autoencoder":
            return TabularAutoencoderDetector(
                hidden_dim=int(hp.get("hidden_dim", 32)),
                latent_dim=int(hp.get("latent_dim", 8)),
                epochs=int(hp.get("epochs", 25)),
                lr=float(hp.get("lr", 1e-3)),
                contamination=float(hp.get("contamination", 0.05)),
                seed=seed,
                device=device,
            )
        if ad == "kmeans":
            return KMeans(
                n_clusters=int(hp.get("n_clusters", 4)),
                random_state=seed,
                n_init="auto",
            )
        if ad == "hdbscan":
            return CentroidServingHDBSCAN(
                min_cluster_size=int(hp.get("min_cluster_size", 10)),
                min_samples=hp.get("min_samples"),
            )
        if ad == "gmm":
            return GaussianMixture(
                n_components=int(hp.get("n_components", 4)),
                covariance_type=str(hp.get("covariance_type", "full")),
                random_state=seed,
            )
        raise ValueError(f"Unsupported unsupervised adapter '{ad}'.")

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)
        train_df = data_bundle.train
        self.feature_columns_ = self._select_features(train_df)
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
        # Always scale for distance/density/autoencoder unsupervised models
        fe_cfg = self.config.feature_engineering.model_copy(
            update={
                "scaling": "standard"
                if self.config.feature_engineering.scaling == "auto"
                else self.config.feature_engineering.scaling
            }
        )
        feat_pipe = build_feature_pipeline(
            cleaning=self.config.cleaning,
            feature_engineering=fe_cfg,
            feature_selection=self.config.feature_selection.model_copy(update={"method": "none"}),
            adapter_name="linear",
            task_type="regression",
            seed=self.config.seed,
        )

        start = time.perf_counter()
        with VRAMTracker() as vram:
            X_t = feat_pipe.fit_transform(X_train)
            estimator = self._build_estimator(device)
            estimator.fit(X_t)
            self.pipeline_ = Pipeline([("preprocessor", feat_pipe), ("estimator", estimator)])
            if self.config.evaluation.ood_detection:
                self.ood_profile_ = fit_ood_profile(X_train, self.feature_columns_)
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
            raise RuntimeError(f"{self.config.adapter} must be fitted before evaluate().")
        df = data_bundle.splits[split]
        X = df[self.feature_columns_]
        X_t = self.pipeline_.named_steps["preprocessor"].transform(X)
        est = self.pipeline_.named_steps["estimator"]

        if self.config.task_type == "anomaly_detection":
            raw_preds = est.predict(X_t)
            scores = _anomaly_scores(est, X_t)
            y_true: np.ndarray | None = None
            tcol = self.config.dataset.target_column
            if tcol and tcol in df.columns:
                raw_y = df[tcol]
                if pd.api.types.is_numeric_dtype(raw_y):
                    y_true = (raw_y.to_numpy(dtype=float) > 0).astype(int)
                else:
                    lower = raw_y.astype(str).str.lower()
                    pos_kw = {"1", "true", "anomaly", "outlier", "fraud", "attack", "yes"}
                    neg_kw = {"0", "false", "normal", "healthy", "benign", "no"}
                    if lower.isin(pos_kw).any():
                        y_true = lower.isin(pos_kw).astype(int).to_numpy()
                    elif lower.isin(neg_kw).any():
                        y_true = (~lower.isin(neg_kw)).astype(int).to_numpy()
                    else:
                        vc = lower.value_counts()
                        minority = vc.index[-1] if len(vc) >= 2 else None
                        y_true = (lower == minority).astype(int).to_numpy() if minority else None
            return compute_anomaly_metrics(raw_preds=raw_preds, scores=scores, y_true=y_true)

        # Clustering
        labels = est.predict(X_t)
        return compute_clustering_metrics(X_t, labels)

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.config.adapter} must be fitted before predict().")
        X = df[self.feature_columns_]
        X_t = self.pipeline_.named_steps["preprocessor"].transform(X)
        est = self.pipeline_.named_steps["estimator"]

        if self.config.task_type == "anomaly_detection":
            raw_preds = est.predict(X_t)
            scores = _anomaly_scores(est, X_t)
            return {
                "predictions": ["anomaly" if int(p) == -1 else "normal" for p in raw_preds],
                "anomaly_scores": [round(float(s), 6) for s in scores],
            }

        labels = [int(c) for c in est.predict(X_t)]
        probs = est.predict_proba(X_t).tolist() if hasattr(est, "predict_proba") else None
        return {"predictions": labels, "probabilities": probs}

    def export(self, output_dir: Path) -> Path:
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.config.adapter} must be fitted before export().")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "model.joblib"
        bundle = {
            "pipeline": self.pipeline_,
            "feature_columns": self.feature_columns_,
            "numeric_columns": self.numeric_columns_,
            "categorical_columns": self.categorical_columns_,
            "target_column": self.config.dataset.target_column,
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
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path


for _unsup_adapter in ANOMALY_ADAPTERS + CLUSTERING_ADAPTERS:
    register_trainer(_unsup_adapter, UnsupervisedTrainer)
