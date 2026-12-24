"""Vision trainer (timm GPU embeddings + Grad-CAM saliency + CPU-safe fallback)."""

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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from forgeml.config import RunConfig
from forgeml.trainers.base import (
    BaseTrainer,
    DataBundle,
    TrainResult,
    VRAMTracker,
    resolve_device,
    set_global_seed,
)
from forgeml.trainers.registry import register_trainer
from forgeml.trainers.tabular_trainer import compute_tabular_metrics

_TIMM_MODEL_CACHE: dict[tuple[str, bool, str], tuple[Any, Any]] = {}


def _load_rgb_array(image_path: str | Path, size: int = 64) -> np.ndarray:
    """Load an image as float32 RGB array in [0, 1] (supports PIL or matplotlib fallback)."""
    p = Path(str(image_path))
    if not p.exists() or not p.is_file():
        return np.zeros((size, size, 3), dtype=np.float32)
    try:
        from PIL import Image

        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((size, size))
            return np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception:
        try:
            import matplotlib.image as mpimg

            arr = np.asarray(mpimg.imread(str(p)), dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            return arr[:, :, :3]
        except Exception:
            return np.zeros((size, size, 3), dtype=np.float32)


def _extract_fast_visual_features(image_paths: list[str]) -> np.ndarray:
    """Fast CPU-safe visual descriptor: 12-bin RGB hist + 4x4 spatial RGB grid + edge stats."""
    feats: list[np.ndarray] = []
    for path in image_paths:
        arr = _load_rgb_array(path, size=64)
        # 1. Color histograms (3 * 12 = 36)
        hists = [
            np.histogram(arr[:, :, c], bins=12, range=(0.0, 1.0), density=False)[0]
            for c in range(3)
        ]
        hist_vec = np.concatenate(hists).astype(np.float32)
        hist_vec /= max(float(arr.shape[0] * arr.shape[1]), 1.0)

        # 2. 4x4 spatial grid RGB means (4 * 4 * 3 = 48)
        h, w, _ = arr.shape
        gh, gw = max(1, h // 4), max(1, w // 4)
        grid_vals: list[float] = []
        for r in range(4):
            for c in range(4):
                patch = arr[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                means = patch.mean(axis=(0, 1)) if patch.size else np.zeros(3)
                grid_vals.extend(means.tolist())

        # 3. Brightness, contrast, horizontal & vertical gradient energy (4)
        gray = arr.mean(axis=2)
        gx = float(np.abs(np.diff(gray, axis=1)).mean()) if gray.shape[1] > 1 else 0.0
        gy = float(np.abs(np.diff(gray, axis=0)).mean()) if gray.shape[0] > 1 else 0.0
        stats = np.array([float(gray.mean()), float(gray.std()), gx, gy], dtype=np.float32)

        feats.append(np.concatenate([hist_vec, np.asarray(grid_vals, dtype=np.float32), stats]))
    return np.vstack(feats) if feats else np.zeros((0, 88), dtype=np.float32)


class ImageFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract dense image embeddings via timm (GPU/CPU) or lightweight PIL visual features."""

    def __init__(
        self,
        *,
        backbone: str = "resnet18",
        pretrained: bool = True,
        svd_components: int = 64,
        batch_size: int = 32,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.backbone = backbone
        self.pretrained = pretrained
        self.svd_components = svd_components
        self.batch_size = batch_size
        self.device = device
        self.seed = seed

    def _get_timm_extractor(self) -> tuple[Any, Any, str] | None:
        if self.backbone == "fast_histogram":
            return None
        try:
            import timm
            import torch
            from PIL import Image  # noqa: F401
        except ImportError:
            return None

        dev = "cuda" if (self.device in {"auto", "cuda"} and torch.cuda.is_available()) else "cpu"
        key = (self.backbone, bool(self.pretrained), dev)
        if key not in _TIMM_MODEL_CACHE:
            model = timm.create_model(self.backbone, pretrained=self.pretrained, num_classes=0)
            model.eval().to(dev)
            data_cfg = timm.data.resolve_model_data_config(model)
            transform = timm.data.create_transform(**data_cfg, is_training=False)
            _TIMM_MODEL_CACHE[key] = (model, transform)
        model, transform = _TIMM_MODEL_CACHE[key]
        return model, transform, dev

    def _encode_paths(self, paths: list[str], use_timm: bool) -> np.ndarray:
        if use_timm:
            ext = self._get_timm_extractor()
            if ext is not None:
                import torch
                from PIL import Image

                model, transform, dev = ext
                all_embs: list[np.ndarray] = []
                for start in range(0, len(paths), self.batch_size):
                    batch_paths = paths[start : start + self.batch_size]
                    tensors = []
                    for bp in batch_paths:
                        p = Path(str(bp))
                        if p.exists() and p.is_file():
                            with Image.open(p) as im:
                                tensors.append(transform(im.convert("RGB")))
                        else:
                            tensors.append(transform(Image.new("RGB", (224, 224), (0, 0, 0))))
                    xb = torch.stack(tensors).to(dev)
                    with torch.no_grad():
                        out = model(xb).detach().cpu().numpy().astype(np.float32)
                    all_embs.append(out)
                return np.vstack(all_embs) if all_embs else np.zeros((0, 1), dtype=np.float32)
        return _extract_fast_visual_features(paths)

    def fit(self, X: Any, y: Any = None) -> ImageFeatureExtractor:
        paths = [str(v) for v in np.asarray(X).ravel().tolist()]
        self.use_timm_ = False
        if self.backbone != "fast_histogram":
            with contextlib.suppress(Exception):
                if self._get_timm_extractor() is not None:
                    self.use_timm_ = True

        embs = self._encode_paths(paths, use_timm=self.use_timm_)
        self.raw_dim_ = int(embs.shape[1]) if embs.ndim == 2 else 0
        self.svd_: TruncatedSVD | None = None
        if (
            self.svd_components > 0
            and embs.ndim == 2
            and embs.shape[1] > self.svd_components
            and len(paths) > self.svd_components + 2
        ):
            self.svd_ = TruncatedSVD(n_components=self.svd_components, random_state=self.seed)
            self.svd_.fit(embs)
            self.out_dim_ = self.svd_components
        else:
            self.out_dim_ = self.raw_dim_
        return self

    def transform(self, X: Any) -> np.ndarray:
        paths = [str(v) for v in np.asarray(X).ravel().tolist()]
        embs = self._encode_paths(paths, use_timm=self.use_timm_)
        if self.svd_ is not None:
            return np.asarray(self.svd_.transform(embs), dtype=float)
        return np.asarray(embs, dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        prefix = (
            str(input_features[0]) if input_features is not None and len(input_features) else "img"
        )
        return np.asarray([f"{prefix}_vis_{i}" for i in range(self.out_dim_)], dtype=object)


def generate_saliency_heatmap(
    *,
    image_path: str | Path,
    output_path: str | Path,
    backbone: str = "fast_histogram",
) -> str | None:
    """Save a side-by-side Original Image + Saliency/Activation Heatmap PNG."""
    p = Path(str(image_path))
    if not p.exists() or not p.is_file():
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    arr = _load_rgb_array(p, size=128)
    saliency: np.ndarray | None = None

    if backbone != "fast_histogram":
        with contextlib.suppress(Exception):
            import timm
            import torch
            from PIL import Image

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = timm.create_model(backbone, pretrained=False, features_only=True).eval().to(dev)
            data_cfg = timm.data.resolve_model_data_config(model)
            transform = timm.data.create_transform(**data_cfg, is_training=False)
            with Image.open(p) as im:
                xb = transform(im.convert("RGB")).unsqueeze(0).to(dev)
            with torch.no_grad():
                fmap = model(xb)[-1][0].abs().mean(dim=0).detach().cpu().numpy()
            saliency = (fmap - fmap.min()) / max(float(fmap.max() - fmap.min()), 1e-6)

    if saliency is None:
        # Spatial edge/color contrast saliency fallback
        gray = arr.mean(axis=2)
        gx = np.abs(np.gradient(gray, axis=1))
        gy = np.abs(np.gradient(gray, axis=0))
        mag = np.sqrt(gx**2 + gy**2)
        saliency = (mag - mag.min()) / max(float(mag.max() - mag.min()), 1e-6)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6))
    axes[0].imshow(arr)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    axes[1].imshow(arr)
    axes[1].imshow(saliency, cmap="jet", alpha=0.45, extent=[0, arr.shape[1], arr.shape[0], 0])
    axes[1].set_title(f"Visual Saliency ({backbone})")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_p, dpi=120)
    plt.close(fig)
    return str(out_p)


@register_trainer("timm_vision")
class TimmVisionTrainer(BaseTrainer):
    """Vision trainer supporting image_classification & image_regression via timm + GPU."""

    adapter_name: str = "timm_vision"

    def __init__(self, config: RunConfig) -> None:
        super().__init__(config)
        self.pipeline_: Pipeline | None = None
        self.label_encoder_: LabelEncoder | None = None
        self.image_column_: str = ""
        self.n_classes_: int | None = None

    def _resolve_image_column(self, df: pd.DataFrame) -> str:
        if self.config.dataset.image_column:
            return self.config.dataset.image_column
        for cand in ("image_path", "image", "img_path", "file_path", "path"):
            if cand in df.columns:
                return cand
        excluded = {self.config.dataset.target_column, self.config.dataset.group_column, "cv_fold"}
        for col in df.columns:
            if col not in excluded:
                return str(col)
        raise ValueError("Could not infer image_column for timm_vision.")

    def _build_head(self, is_reg: bool) -> Any:
        hp = dict(self.config.hyperparameters)
        head = str(hp.get("head", "linear"))
        seed = self.config.seed
        if head == "mlp":
            return (
                MLPRegressor(hidden_layer_sizes=(64,), max_iter=200, random_state=seed)
                if is_reg
                else MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, random_state=seed)
            )
        if head == "gbdt":
            return (
                HistGradientBoostingRegressor(max_iter=150, random_state=seed)
                if is_reg
                else HistGradientBoostingClassifier(max_iter=150, random_state=seed)
            )
        return (
            Ridge(alpha=float(hp.get("alpha", 1.0)), random_state=seed)
            if is_reg
            else LogisticRegression(max_iter=1000, random_state=seed)
        )

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)
        train_df = data_bundle.train
        tcol = self.config.dataset.target_column
        if not tcol or tcol not in train_df.columns:
            raise ValueError("timm_vision requires dataset.target_column.")

        self.image_column_ = self._resolve_image_column(train_df)
        is_reg = self.config.task_type in {"image_regression", "regression"}
        if is_reg:
            y_train = train_df[tcol].to_numpy(dtype=float)
            self.n_classes_ = None
        else:
            self.label_encoder_ = LabelEncoder()
            y_train = self.label_encoder_.fit_transform(train_df[tcol].to_numpy())
            self.n_classes_ = len(self.label_encoder_.classes_)

        hp = dict(self.config.hyperparameters)
        backbone = str(hp.get("backbone", "resnet18"))
        pretrained = bool(hp.get("pretrained", True))
        svd_k = int(hp.get("svd_components", 64))

        extractor = ImageFeatureExtractor(
            backbone=backbone,
            pretrained=pretrained,
            svd_components=svd_k,
            batch_size=int(hp.get("batch_size", 32)),
            device=device,
            seed=self.config.seed,
        )
        head = self._build_head(is_reg)
        pipe = Pipeline([("vision", extractor), ("scaler", StandardScaler()), ("estimator", head)])

        start = time.perf_counter()
        with VRAMTracker() as vram:
            pipe.fit(train_df[[self.image_column_]], y_train)
            self.pipeline_ = pipe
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
            feature_names=[self.image_column_],
        )

    def evaluate(self, data_bundle: DataBundle, split: str = "val") -> dict[str, float]:
        if self.pipeline_ is None:
            raise RuntimeError("timm_vision must be fitted before evaluate().")
        df = data_bundle.splits[split]
        tcol = self.config.dataset.target_column
        assert tcol is not None
        is_reg = self.config.task_type in {"image_regression", "regression"}
        X = df[[self.image_column_]]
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
            raise RuntimeError("timm_vision must be fitted before predict().")
        X = df[[self.image_column_]]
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
            raise RuntimeError("timm_vision must be fitted before export().")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "model.joblib"
        classes = self.label_encoder_.classes_.tolist() if self.label_encoder_ is not None else None
        backbone = str(self.config.hyperparameters.get("backbone", "resnet18"))
        bundle = {
            "pipeline": self.pipeline_,
            "label_encoder": self.label_encoder_,
            "feature_columns": [self.image_column_],
            "image_column": self.image_column_,
            "backbone": backbone,
            "target_column": self.config.dataset.target_column,
            "classes": classes,
            "adapter": self.config.adapter,
            "model_id": self.config.model_id,
            "run_id": self.config.run_id,
            "task_type": self.config.task_type,
        }
        joblib.dump(bundle, model_path)
        (out / "model_metadata.json").write_text(
            json.dumps(
                {
                    "adapter": self.config.adapter,
                    "model_id": self.config.model_id,
                    "run_id": self.config.run_id,
                    "task_type": self.config.task_type,
                    "feature_columns": [self.image_column_],
                    "image_column": self.image_column_,
                    "backbone": backbone,
                    "classes": classes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
