"""Learning-to-Rank trainer suite (XGBRanker, LGBMRanker, CatBoostRanker, sklearn fallback)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from forgeml.config import RANKING_ADAPTERS, RunConfig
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


def _dcg_at_k(relevances: np.ndarray, k: int) -> float:
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=float))
    return float(np.sum((np.power(2.0, rel) - 1.0) / discounts))


def compute_ranking_metrics(
    *,
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
) -> dict[str, float]:
    """Compute grouped Learning-to-Rank metrics: NDCG@5, NDCG@10, MRR, MAP@10, Recall@10."""
    df = pd.DataFrame(
        {"g": groups, "y": np.asarray(y_true, dtype=float), "s": np.asarray(scores, dtype=float)}
    )
    ndcg5_list: list[float] = []
    ndcg10_list: list[float] = []
    mrr_list: list[float] = []
    map10_list: list[float] = []
    rec10_list: list[float] = []

    for _, grp in df.groupby("g", sort=False):
        y_arr = grp["y"].to_numpy()
        s_arr = grp["s"].to_numpy()
        order = np.argsort(-s_arr, kind="mergesort")
        y_sorted = y_arr[order]
        y_ideal = np.sort(y_arr)[::-1]

        idcg5 = _dcg_at_k(y_ideal, 5)
        idcg10 = _dcg_at_k(y_ideal, 10)
        ndcg5_list.append(_dcg_at_k(y_sorted, 5) / idcg5 if idcg5 > 0 else 1.0)
        ndcg10_list.append(_dcg_at_k(y_sorted, 10) / idcg10 if idcg10 > 0 else 1.0)

        pos_mask = y_sorted > 0
        total_pos = int(np.sum(y_arr > 0))
        if total_pos == 0:
            mrr_list.append(0.0)
            map10_list.append(0.0)
            rec10_list.append(1.0)
            continue

        pos_positions = np.flatnonzero(pos_mask)
        mrr_list.append(1.0 / float(pos_positions[0] + 1) if pos_positions.size > 0 else 0.0)

        top10 = pos_mask[:10]
        rec10_list.append(float(np.sum(top10)) / float(total_pos))
        hits = 0
        ap_sum = 0.0
        for rank_idx, is_hit in enumerate(top10, start=1):
            if is_hit:
                hits += 1
                ap_sum += hits / float(rank_idx)
        map10_list.append(ap_sum / float(min(total_pos, 10)))

    return {
        "ndcg_at_5": round(float(np.mean(ndcg5_list)) if ndcg5_list else 0.0, 6),
        "ndcg_at_10": round(float(np.mean(ndcg10_list)) if ndcg10_list else 0.0, 6),
        "mrr": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 6),
        "map_at_10": round(float(np.mean(map10_list)) if map10_list else 0.0, 6),
        "recall_at_10": round(float(np.mean(rec10_list)) if rec10_list else 0.0, 6),
    }


def _group_sizes(groups: np.ndarray) -> np.ndarray:
    """Compute contiguous group lengths for sorted query/group arrays."""
    if len(groups) == 0:
        return np.array([], dtype=int)
    _, idx, counts = np.unique(groups, return_index=True, return_counts=True)
    order = np.argsort(idx)
    return counts[order]


class RankingTrainer(BaseTrainer):
    """Grouped Learning-to-Rank adapter (XGB, LGBM, CatBoost, and sklearn fallback)."""

    adapter_name: str = "ranking"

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
        excluded = {c for c in (ds.target_column, ds.group_column, "cv_fold") if c}
        cols = [str(c) for c in df.columns if c not in excluded]
        if not cols:
            raise ValueError("No feature columns left for learning_to_rank.")
        return cols

    def _sort_by_group(self, df: pd.DataFrame) -> pd.DataFrame:
        gcol = self.config.dataset.group_column
        if not gcol or gcol not in df.columns:
            raise ValueError("learning_to_rank requires dataset.group_column.")
        return df.sort_values(gcol, kind="mergesort").reset_index(drop=True)

    def _fit_ranker(
        self,
        X_t: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        *,
        device: str,
    ) -> Any:
        hp = dict(self.config.hyperparameters)
        seed = self.config.seed
        ad = self.config.adapter

        if ad == "xgb_ranker":
            import xgboost as xgb

            hp.setdefault("objective", "rank:ndcg")
            hp.setdefault("n_estimators", 200)
            hp.setdefault("learning_rate", 0.05)
            hp.setdefault("max_depth", 6)
            hp.setdefault("random_state", seed)
            hp.setdefault("n_jobs", -1)
            if device == "cuda" and "device" not in hp:
                hp.setdefault("tree_method", "hist")
                hp["device"] = "cuda"
            est = xgb.XGBRanker(**hp)
            est.fit(X_t, y, group=_group_sizes(groups), verbose=False)
            return est

        if ad == "lgbm_ranker":
            import lightgbm as lgb

            default_jobs = (
                1
                if threading.current_thread() is not threading.main_thread()
                else min(4, os.cpu_count() or 4)
            )
            hp.setdefault("objective", "lambdarank")
            hp.setdefault("n_estimators", 200)
            hp.setdefault("learning_rate", 0.05)
            hp.setdefault("num_leaves", 31)
            hp.setdefault("random_state", seed)
            hp.setdefault("n_jobs", default_jobs)
            hp.setdefault("verbose", -1)
            est = lgb.LGBMRanker(**hp)
            est.fit(X_t, np.asarray(y, dtype=int), group=_group_sizes(groups))
            return est

        if ad == "catboost_ranker":
            from catboost import CatBoostRanker, Pool

            hp.setdefault("loss_function", "YetiRank")
            hp.setdefault("iterations", 250)
            hp.setdefault("learning_rate", 0.05)
            hp.setdefault("depth", 6)
            hp.setdefault("random_seed", seed)
            hp.setdefault("verbose", 0)
            hp.setdefault("allow_writing_files", False)
            est = CatBoostRanker(**hp)
            pool = Pool(data=X_t, label=y, group_id=groups.astype(str))
            est.fit(pool)
            return est

        # sklearn_ranker: fast CPU-safe HistGradientBoostingRegressor pointwise ranker
        est = HistGradientBoostingRegressor(
            max_iter=int(hp.get("max_iter", 200)),
            max_depth=int(hp.get("max_depth", 6)),
            learning_rate=float(hp.get("learning_rate", 0.05)),
            random_state=seed,
        )
        est.fit(X_t, y)
        return est

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)
        train_df = self._sort_by_group(data_bundle.train)
        ds = self.config.dataset
        assert ds.target_column and ds.group_column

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
        y_train = train_df[ds.target_column].to_numpy(dtype=float)
        g_train = train_df[ds.group_column].to_numpy()

        feat_pipe = build_feature_pipeline(
            cleaning=self.config.cleaning,
            feature_engineering=self.config.feature_engineering,
            feature_selection=self.config.feature_selection,
            adapter_name="gradient_boosting",
            task_type="regression",
            seed=self.config.seed,
        )

        start = time.perf_counter()
        with VRAMTracker() as vram:
            X_t = feat_pipe.fit_transform(X_train, y_train)
            est = self._fit_ranker(X_t, y_train, g_train, device=device)
            self.pipeline_ = Pipeline([("preprocessor", feat_pipe), ("estimator", est)])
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
        ds = self.config.dataset
        assert ds.target_column and ds.group_column
        df = self._sort_by_group(data_bundle.splits[split])
        X = df[self.feature_columns_]
        scores = np.asarray(self.pipeline_.predict(X), dtype=float)
        return compute_ranking_metrics(
            y_true=df[ds.target_column].to_numpy(dtype=float),
            scores=scores,
            groups=df[ds.group_column].to_numpy(),
        )

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        if self.pipeline_ is None:
            raise RuntimeError(f"{self.config.adapter} must be fitted before predict().")
        X = df[self.feature_columns_]
        scores = np.asarray(self.pipeline_.predict(X), dtype=float)
        return {"predictions": [round(float(s), 6) for s in scores]}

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
            "group_column": self.config.dataset.group_column,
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
                    "group_column": self.config.dataset.group_column,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path


for _rank_adapter in RANKING_ADAPTERS:
    register_trainer(_rank_adapter, RankingTrainer)
