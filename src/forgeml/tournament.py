"""Fair multi-model, multi-param, multi-split Auto-Tournament engine with live SSE updates."""

from __future__ import annotations

import itertools
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from forgeml.config import (
    CalibrationMethod,
    CleaningConfig,
    CostMatrixConfig,
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    FeatureSelectionConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
    RunMetadata,
    TableJoinConfig,
    TaskType,
)
from forgeml.data.clean import (
    add_causal_time_features,
    apply_stage1_cleaning,
    discover_splits,
    is_remote_uri,
    load_dataframe,
)
from forgeml.data.relational import apply_relational_joins
from forgeml.hpo import run_bayesian_hpo
from forgeml.progress import (
    RunProgress,
    get_active_progress,
    reset_active_progress,
    set_active_progress,
)
from forgeml.trainers.base import DataBundle, set_global_seed
from forgeml.trainers.registry import create_trainer
from forgeml.trainers.tabular_trainer import TABULAR_MODEL_CATALOG, list_tabular_models
from forgeml.wizard.compiler import write_compiled_config

SplitScheme = Literal[
    "cv_5fold",
    "cv_3fold",
    "holdout_80_20",
    "holdout_70_30",
    "train_val_test_70_15_15",
    "time_series_cv",
    "time_holdout_80_20",
]
TournamentDepth = Literal["fast", "balanced", "thorough"]


class CustomModelEntry(BaseModel):
    """Optional user-supplied sklearn-compatible estimator included in a tournament."""

    name: str = Field(..., min_length=1)
    class_path: str = Field(..., min_length=3)
    params: dict[str, Any] = Field(default_factory=dict)


class TournamentRequest(BaseModel):
    """Configuration for a multi-model, multi-preset, multi-split ForgeML Auto-Tournament."""

    dataset_path: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    run_prefix: str | None = None
    task_type: TaskType = "classification"
    target_column: str | None = None
    target_columns: list[str] = Field(default_factory=list)
    label_delimiter: str = ","
    group_column: str | None = None
    time_column: str | None = None
    entity_id_column: str | None = None
    joins: list[TableJoinConfig] = Field(default_factory=list)
    max_rows: int | None = Field(default=None, ge=10)
    models: list[str] = Field(default_factory=lambda: ["all"])
    custom_models: list[CustomModelEntry] = Field(default_factory=list)
    depth: TournamentDepth = "fast"
    custom_param_grids: dict[str, dict[str, list[Any]]] = Field(default_factory=dict)
    split_schemes: list[SplitScheme] = Field(default_factory=lambda: ["cv_5fold", "holdout_70_30"])
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    feature_engineering: FeatureEngineeringConfig = Field(default_factory=FeatureEngineeringConfig)
    feature_selection: FeatureSelectionConfig = Field(default_factory=FeatureSelectionConfig)
    primary_metric: str | None = None
    higher_is_better: bool | None = None
    calibration: CalibrationMethod = "none"
    optimize_threshold: bool = False
    cost_matrix: CostMatrixConfig | None = None
    slice_columns: list[str] = Field(default_factory=list)
    min_slice_score: float | None = None
    max_p99_latency_ms: float | None = Field(default=None, gt=0.0)
    hpo_trials: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Optional Optuna Bayesian HPO trials per top finalist adapter.",
    )
    hpo_top_k: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Number of top distinct finalist adapters to optimize with Optuna HPO.",
    )
    enable_stacking: bool = Field(
        default=False,
        description="Train and compete a leak-free OOF stacking ensemble of top base models.",
    )
    stacking_top_k: int = Field(default=3, ge=2, le=5)
    stacking_mode: Literal["stacking", "blend"] = "stacking"
    max_minutes: float = Field(default=10.0, gt=0.1, le=120.0)
    seed: int = 42
    promote_winner: bool = True


class TrialResult(BaseModel):
    """Single (model, preset/params) benchmark result aggregated across all shared splits."""

    rank: int = 0
    trial_id: str
    adapter: str
    display_name: str
    family: str
    preset: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    primary_metric: str
    mean_score: float | None = None
    std_score: float | None = None
    min_score: float | None = None
    max_score: float | None = None
    per_scheme_scores: dict[str, float] = Field(default_factory=dict)
    train_time_sec: float = 0.0
    status: str = "ok"  # ok | failed | skipped
    error: str | None = None


class TournamentSummary(BaseModel):
    """Final Auto-Tournament leaderboard and optional promoted winner metadata."""

    model_id: str
    task_type: str
    primary_metric: str
    higher_is_better: bool
    split_schemes: list[str]
    total_trials: int
    completed_trials: int
    elapsed_sec: float
    leaderboard: list[TrialResult] = Field(default_factory=list)
    winner: TrialResult | None = None
    winner_config_path: str | None = None
    promotion_result: dict[str, Any] | None = None


def _default_metric_for_task(task_type: str, target_column: str | None = None) -> tuple[str, bool]:
    if task_type == "regression":
        return "rmse", False
    if task_type == "clustering":
        return "silhouette_score", True
    if task_type == "learning_to_rank":
        return "ndcg_at_10", True
    if task_type == "anomaly_detection":
        return ("pr_auc", True) if target_column else ("mean_anomaly_score", True)
    return "f1_macro", True


def _expand_candidates(req: TournamentRequest) -> list[tuple[str, str, str, str, dict[str, Any]]]:
    """Return list of (adapter, display_name, family, preset_label, hyperparameters)."""
    compatible = {m["name"] for m in list_tabular_models(req.task_type)}
    if "all" in req.models or not req.models:
        chosen_models = [
            m["name"]
            for m in list_tabular_models(req.task_type)
            if m["name"] != "stacking_ensemble"
        ]
    else:
        chosen_models = [m for m in req.models if m in compatible]

    max_presets = {"fast": 1, "balanced": 2, "thorough": 99}[req.depth]
    candidates: list[tuple[str, str, str, str, dict[str, Any]]] = []

    for adapter_name in chosen_models:
        spec = TABULAR_MODEL_CATALOG[adapter_name]
        # Custom grid override if supplied for this adapter
        if adapter_name in req.custom_param_grids and req.custom_param_grids[adapter_name]:
            grid = req.custom_param_grids[adapter_name]
            keys = sorted(grid.keys())
            values = [grid[k] for k in keys]
            for idx, combo in enumerate(itertools.product(*values), start=1):
                hp = dict(zip(keys, combo, strict=True))
                preset_lbl = f"grid_{idx}(" + ",".join(f"{k}={v}" for k, v in hp.items()) + ")"
                candidates.append((adapter_name, spec.display_name, spec.family, preset_lbl, hp))
        else:
            preset_items = list(spec.presets.items())[:max_presets]
            for preset_name, preset_hp in preset_items:
                candidates.append(
                    (adapter_name, spec.display_name, spec.family, preset_name, dict(preset_hp))
                )

    for cm in req.custom_models:
        candidates.append(
            (
                "custom",
                f"Custom: {cm.name}",
                "Custom Plugin",
                "custom",
                {"class_path": cm.class_path, "params": cm.params},
            )
        )

    return candidates


def _build_shared_splits(
    dev_df: pd.DataFrame,
    *,
    req: TournamentRequest,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build identical (scheme_label, train_idx, val_idx) splits shared by ALL candidates."""
    n = len(dev_df)
    idx_all = np.arange(n)
    seed = req.seed
    target = req.target_column
    group_col = req.group_column
    stratify_y = (
        dev_df[target]
        if req.task_type == "classification"
        and target
        and target in dev_df.columns
        and int(dev_df[target].value_counts().min()) >= 3
        else None
    )

    split_pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for scheme in req.split_schemes:
        if scheme == "time_series_cv":
            k_eff = min(5, max(2, n // 4 - 1))
            if k_eff >= 2:
                tscv = TimeSeriesSplit(n_splits=k_eff)
                for tr, va in tscv.split(dev_df):
                    split_pairs.append((scheme, tr, va))
        elif scheme == "time_holdout_80_20":
            cut = max(2, int(round(n * 0.8)))
            split_pairs.append((scheme, idx_all[:cut], idx_all[cut:]))
        elif scheme in {"cv_5fold", "cv_3fold"}:
            k = 5 if scheme == "cv_5fold" else 3
            if group_col and group_col in dev_df.columns:
                n_grp = int(dev_df[group_col].nunique(dropna=True))
                k_eff = min(k, n_grp)
                if k_eff >= 2:
                    gkf = GroupKFold(n_splits=k_eff)
                    for tr, va in gkf.split(dev_df, groups=dev_df[group_col]):
                        split_pairs.append((scheme, tr, va))
            elif stratify_y is not None:
                k_eff = min(k, int(dev_df[target].value_counts().min())) if target else k
                if k_eff >= 2:
                    skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed)
                    for tr, va in skf.split(dev_df, stratify_y):
                        split_pairs.append((scheme, tr, va))
            else:
                k_eff = min(k, n)
                if k_eff >= 2:
                    kf = KFold(n_splits=k_eff, shuffle=True, random_state=seed)
                    for tr, va in kf.split(dev_df):
                        split_pairs.append((scheme, tr, va))
        else:
            val_frac = (
                0.2 if scheme == "holdout_80_20" else (0.3 if scheme == "holdout_70_30" else 0.18)
            )
            if group_col and group_col in dev_df.columns:
                gss = GroupShuffleSplit(
                    n_splits=1, test_size=val_frac, random_state=seed + len(split_pairs)
                )
                tr, va = next(gss.split(dev_df, groups=dev_df[group_col]))
                split_pairs.append((scheme, tr, va))
            else:
                tr, va = train_test_split(
                    idx_all,
                    test_size=val_frac,
                    random_state=seed + len(split_pairs),
                    stratify=stratify_y,
                )
                split_pairs.append((scheme, tr, va))

    return split_pairs


def _sort_leaderboard(trials: list[TrialResult], *, higher_is_better: bool) -> list[TrialResult]:
    def _sort_key(t: TrialResult) -> tuple[int, float, float, float]:
        if t.status != "ok" or t.mean_score is None:
            return (1, 0.0, 0.0, t.train_time_sec)
        score_key = -t.mean_score if higher_is_better else t.mean_score
        std_key = t.std_score if t.std_score is not None else 0.0
        return (0, score_key, std_key, t.train_time_sec)

    ordered = sorted(trials, key=_sort_key)
    for idx, t in enumerate(ordered, start=1):
        t.rank = idx if t.status == "ok" else 0
    return ordered


def run_auto_tournament(
    req: TournamentRequest,
    *,
    tracking_uri: str = "sqlite:///mlflow.db",
    runs_config_dir: str | Path = "configs/runs",
    processed_root: str | Path = "data/processed",
    artifact_root: str | Path = "artifacts/models",
    eval_root: str | Path = "artifacts/eval",
    bundle_root: str | Path = "artifacts/bundles",
    prod_root: str | Path = "prod",
    tracker: RunProgress | None = None,
) -> TournamentSummary:
    """Execute fair multi-model, multi-preset, multi-split Auto-Tournament with live SSE updates."""
    active_tracker = tracker or get_active_progress()
    start_mono = time.monotonic()
    deadline = start_mono + req.max_minutes * 60.0
    set_global_seed(req.seed)

    default_metric, default_hib = _default_metric_for_task(req.task_type, req.target_column)
    primary_metric = req.primary_metric or default_metric
    if req.higher_is_better is not None:
        higher_is_better = req.higher_is_better
    elif primary_metric in {
        "rmse",
        "mae",
        "mape",
        "smape",
        "rmsle",
        "log_loss",
        "brier_score",
        "hamming_loss",
        "expected_cost",
        "davies_bouldin",
    }:
        higher_is_better = False
    else:
        higher_is_better = default_hib

    if active_tracker is not None:
        active_tracker.start_stage(
            1,
            f"Loading & cleaning {req.dataset_path}; locking shared splits {req.split_schemes}...",
        )

    if is_remote_uri(req.dataset_path):
        raw_df = load_dataframe(
            req.dataset_path, max_rows=req.max_rows, time_column=req.time_column
        )
    else:
        discovered = discover_splits(req.dataset_path)
        raw_df = (
            load_dataframe(discovered["all"], max_rows=req.max_rows, time_column=req.time_column)
            if "all" in discovered
            else pd.concat(
                [
                    load_dataframe(p, max_rows=req.max_rows, time_column=req.time_column)
                    for p in discovered.values()
                ],
                ignore_index=True,
            )
        )
    if req.joins:
        raw_df, _ = apply_relational_joins(raw_df, req.joins)
    cleaned_df, clean_prev = apply_stage1_cleaning(
        raw_df,
        cleaning=req.cleaning,
        target_column=req.target_column if req.task_type != "multilabel_classification" else None,
        group_column=req.group_column,
    )
    if req.time_column and (
        req.feature_engineering.time_lags or req.feature_engineering.rolling_windows
    ):
        cleaned_df = add_causal_time_features(
            cleaned_df,
            time_column=req.time_column,
            target_column=req.target_column,
            entity_id_column=req.entity_id_column,
            lags=req.feature_engineering.time_lags,
            rolling_windows=req.feature_engineering.rolling_windows,
        )

    # Lock an untouched 20% test set for final winner verification; benchmark on 80% dev pool
    if req.time_column and req.time_column in cleaned_df.columns:
        ordered = cleaned_df.copy()
        ordered["_forgeml_ts"] = pd.to_datetime(ordered[req.time_column], errors="coerce")
        if ordered["_forgeml_ts"].isna().all():
            ordered["_forgeml_ts"] = ordered[req.time_column]
        ordered = (
            ordered.sort_values("_forgeml_ts", kind="mergesort")
            .drop(columns=["_forgeml_ts"])
            .reset_index(drop=True)
        )
        cut_test = max(4, int(round(len(ordered) * 0.8)))
        dev_df = ordered.iloc[:cut_test].reset_index(drop=True)
    else:
        strat_lock = (
            cleaned_df[req.target_column]
            if req.task_type == "classification"
            and req.target_column
            and int(cleaned_df[req.target_column].value_counts().min()) >= 4
            else None
        )
        if req.group_column and req.group_column in cleaned_df.columns:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=req.seed)
            dev_idx, _ = next(gss.split(cleaned_df, groups=cleaned_df[req.group_column]))
            dev_df = cleaned_df.iloc[dev_idx].reset_index(drop=True)
        else:
            dev_df, _ = train_test_split(
                cleaned_df,
                test_size=0.2,
                random_state=req.seed,
                stratify=strat_lock,
            )
            dev_df = dev_df.reset_index(drop=True)

    shared_splits = _build_shared_splits(dev_df, req=req)
    candidates = _expand_candidates(req)
    if not candidates:
        raise ValueError(f"No compatible models selected for task_type '{req.task_type}'.")

    if active_tracker is not None:
        active_tracker.finish_stage(
            1,
            f"Cleaned {clean_prev.rows_before}->{clean_prev.rows_after} rows; "
            f"locked {len(shared_splits)} shared split(s) for {len(candidates)} trial(s).",
        )
        active_tracker.start_stage(
            2,
            f"Running Auto-Tournament: {len(candidates)} trials across {req.split_schemes}...",
        )

    trials: list[TrialResult] = []
    run_prefix = req.run_prefix or f"{req.model_id}_tourney"

    for idx, (adapter, display_name, family, preset_lbl, hp) in enumerate(candidates, start=1):
        trial_id = f"{adapter}__{preset_lbl}"
        if time.monotonic() > deadline:
            trials.append(
                TrialResult(
                    trial_id=trial_id,
                    adapter=adapter,
                    display_name=display_name,
                    family=family,
                    preset=preset_lbl,
                    hyperparameters=hp,
                    primary_metric=primary_metric,
                    status="skipped",
                    error="Time budget exceeded",
                )
            )
            continue

        if active_tracker is not None:
            active_tracker.log(
                f"[Tournament {idx}/{len(candidates)}] Testing {display_name} ({preset_lbl})..."
            )

        t0 = time.perf_counter()
        scheme_buckets: dict[str, list[float]] = {}
        all_scores: list[float] = []
        trial_error: str | None = None

        try:
            trial_cfg = RunConfig(
                run_id=f"{run_prefix}_t{idx}",
                model_id=req.model_id,
                adapter=adapter,
                task_type=req.task_type,
                seed=req.seed,
                dataset=DatasetConfig(
                    path=req.dataset_path,
                    target_column=req.target_column,
                    target_columns=req.target_columns,
                    label_delimiter=req.label_delimiter,
                    group_column=req.group_column,
                    split_strategy="pre_split",
                ),
                cleaning=req.cleaning,
                feature_engineering=req.feature_engineering,
                feature_selection=req.feature_selection,
                hyperparameters=hp,
                evaluation=EvaluationConfig(
                    primary_metric=primary_metric,
                    higher_is_better=higher_is_better,
                    calibration=(
                        req.calibration if primary_metric in {"brier_score", "log_loss"} else "none"
                    ),
                    optimize_threshold=req.optimize_threshold,
                    cost_matrix=req.cost_matrix,
                    slice_columns=req.slice_columns,
                    min_slice_score=req.min_slice_score,
                ),
                mlflow=MLflowConfig(
                    tracking_uri=tracking_uri,
                    experiment_name=f"forgeml-{req.model_id}",
                ),
                hardware=HardwareConfig(device="auto"),
            )

            tok = set_active_progress(None)
            try:
                for scheme_name, tr_idx, va_idx in shared_splits:
                    tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
                    va_df = dev_df.iloc[va_idx].reset_index(drop=True)
                    bundle = DataBundle(splits={"train": tr_df, "val": va_df})
                    trainer = create_trainer(trial_cfg)
                    res = trainer.fit(bundle)
                    score = res.metrics.get(primary_metric)
                    if score is not None:
                        scheme_buckets.setdefault(scheme_name, []).append(float(score))
                        all_scores.append(float(score))
            finally:
                reset_active_progress(tok)
        except Exception as exc:
            trial_error = str(exc)

        elapsed_trial = round(time.perf_counter() - t0, 3)
        if trial_error or not all_scores:
            trial = TrialResult(
                trial_id=trial_id,
                adapter=adapter,
                display_name=display_name,
                family=family,
                preset=preset_lbl,
                hyperparameters=hp,
                primary_metric=primary_metric,
                train_time_sec=elapsed_trial,
                status="failed",
                error=trial_error or f"Metric '{primary_metric}' not computed",
            )
        else:
            arr = np.asarray(all_scores, dtype=float)
            per_scheme = {k: round(float(np.mean(v)), 5) for k, v in scheme_buckets.items()}
            trial = TrialResult(
                trial_id=trial_id,
                adapter=adapter,
                display_name=display_name,
                family=family,
                preset=preset_lbl,
                hyperparameters=hp,
                primary_metric=primary_metric,
                mean_score=round(float(np.mean(arr)), 5),
                std_score=round(float(np.std(arr)), 5),
                min_score=round(float(np.min(arr)), 5),
                max_score=round(float(np.max(arr)), 5),
                per_scheme_scores=per_scheme,
                train_time_sec=elapsed_trial,
                status="ok",
            )

        trials.append(trial)
        ranked = _sort_leaderboard(trials, higher_is_better=higher_is_better)

        if active_tracker is not None:
            best = next((t for t in ranked if t.status == "ok"), None)
            detail = f"Trial {idx}/{len(candidates)}: {display_name} ({preset_lbl}) -> " + (
                f"{primary_metric}={trial.mean_score:.4f} ± {trial.std_score:.4f}"
                if trial.mean_score is not None
                else f"FAILED ({trial.error})"
            )
            active_tracker.record_step(
                step=idx,
                total_steps=len(candidates),
                train_loss=trial.mean_score,
                val_loss=best.mean_score if best else None,
                detail=detail,
            )
            active_tracker.update_metrics(
                {
                    "leaderboard": [t.model_dump(mode="json") for t in ranked],
                    "best_model": best.display_name if best else None,
                    "best_score": best.mean_score if best else None,
                    "primary_metric": primary_metric,
                }
            )
            active_tracker.log(detail, level="ok" if trial.status == "ok" else "warn")

    leaderboard = _sort_leaderboard(trials, higher_is_better=higher_is_better)

    def _eval_hp_on_splits(
        cand_adapter: str,
        cand_hp: dict[str, Any],
        run_tag: str,
    ) -> tuple[list[float], dict[str, list[float]], str | None]:
        s_buckets: dict[str, list[float]] = {}
        scores: list[float] = []
        err_msg: str | None = None
        try:
            sub_cfg = RunConfig(
                run_id=run_tag,
                model_id=req.model_id,
                adapter=cand_adapter,
                task_type=req.task_type,
                seed=req.seed,
                dataset=DatasetConfig(
                    path=req.dataset_path,
                    target_column=req.target_column,
                    target_columns=req.target_columns,
                    label_delimiter=req.label_delimiter,
                    group_column=req.group_column,
                    split_strategy="pre_split",
                ),
                cleaning=req.cleaning,
                feature_engineering=req.feature_engineering,
                feature_selection=req.feature_selection,
                hyperparameters=cand_hp,
                evaluation=EvaluationConfig(
                    primary_metric=primary_metric,
                    higher_is_better=higher_is_better,
                    calibration=(
                        req.calibration if primary_metric in {"brier_score", "log_loss"} else "none"
                    ),
                    optimize_threshold=req.optimize_threshold,
                    cost_matrix=req.cost_matrix,
                    slice_columns=req.slice_columns,
                    min_slice_score=req.min_slice_score,
                    max_p99_latency_ms=req.max_p99_latency_ms,
                ),
                mlflow=MLflowConfig(
                    tracking_uri=tracking_uri,
                    experiment_name=f"forgeml-{req.model_id}",
                ),
                hardware=HardwareConfig(device="auto"),
            )
            tok_inner = set_active_progress(None)
            try:
                for scheme_name, tr_idx, va_idx in shared_splits:
                    tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
                    va_df = dev_df.iloc[va_idx].reset_index(drop=True)
                    bundle = DataBundle(splits={"train": tr_df, "val": va_df})
                    trainer = create_trainer(sub_cfg)
                    res = trainer.fit(bundle)
                    sc = res.metrics.get(primary_metric)
                    if sc is not None:
                        s_buckets.setdefault(scheme_name, []).append(float(sc))
                        scores.append(float(sc))
            finally:
                reset_active_progress(tok_inner)
        except Exception as exc:
            err_msg = str(exc)
        return scores, s_buckets, err_msg

    # Optional Optuna Bayesian HPO on top distinct finalist adapters (v2.4)
    if req.hpo_trials > 0 and time.monotonic() < deadline:
        finalists: list[TrialResult] = []
        seen_adapters: set[str] = set()
        for t in leaderboard:
            if (
                t.status == "ok"
                and t.adapter not in seen_adapters
                and t.adapter not in {"custom", "stacking_ensemble"}
            ):
                seen_adapters.add(t.adapter)
                finalists.append(t)
            if len(finalists) >= req.hpo_top_k:
                break

        for f_idx, finalist in enumerate(finalists, start=1):
            if time.monotonic() >= deadline:
                break
            if active_tracker is not None:
                active_tracker.log(
                    f"[HPO {f_idx}/{len(finalists)}] Bayesian HPO ({req.hpo_trials} trials) "
                    f"on finalist {finalist.display_name}..."
                )
            hpo_t0 = time.perf_counter()
            best_split_buckets: dict[str, list[float]] = {}
            best_split_scores: list[float] = []
            hpo_counter = 0

            def _hpo_objective(
                sampled_hp: dict[str, Any],
                *,
                _adapter: str = finalist.adapter,
                _f_idx: int = f_idx,
            ) -> float | None:
                nonlocal hpo_counter, best_split_buckets, best_split_scores
                hpo_counter += 1
                if time.monotonic() >= deadline:
                    return None
                sc_list, buckets, err = _eval_hp_on_splits(
                    _adapter, sampled_hp, f"{run_prefix}_hpo{_f_idx}_{hpo_counter}"
                )
                if err or not sc_list:
                    return None
                mean_val = float(np.mean(sc_list))
                prev_best = float(np.mean(best_split_scores)) if best_split_scores else None
                is_imp = prev_best is None or (
                    mean_val > prev_best if higher_is_better else mean_val < prev_best
                )
                if is_imp:
                    best_split_scores = list(sc_list)
                    best_split_buckets = dict(buckets)
                return mean_val

            hpo_res = run_bayesian_hpo(
                adapter=finalist.adapter,
                task_type=req.task_type,
                objective_fn=_hpo_objective,
                n_trials=req.hpo_trials,
                higher_is_better=higher_is_better,
                seed=req.seed + f_idx * 17,
                base_params=finalist.hyperparameters,
                timeout_sec=max(5.0, deadline - time.monotonic()),
            )
            hpo_elapsed = round(time.perf_counter() - hpo_t0, 3)
            if best_split_scores:
                arr = np.asarray(best_split_scores, dtype=float)
                per_scheme = {k: round(float(np.mean(v)), 5) for k, v in best_split_buckets.items()}
                hpo_trial = TrialResult(
                    trial_id=f"{finalist.adapter}__hpo_{hpo_res['engine']}",
                    adapter=finalist.adapter,
                    display_name=f"{finalist.display_name} (HPO)",
                    family=finalist.family,
                    preset=f"optuna_{req.hpo_trials}t",
                    hyperparameters=hpo_res["best_params"],
                    primary_metric=primary_metric,
                    mean_score=round(float(np.mean(arr)), 5),
                    std_score=round(float(np.std(arr)), 5),
                    min_score=round(float(np.min(arr)), 5),
                    max_score=round(float(np.max(arr)), 5),
                    per_scheme_scores=per_scheme,
                    train_time_sec=hpo_elapsed,
                    status="ok",
                )
                trials.append(hpo_trial)
                leaderboard = _sort_leaderboard(trials, higher_is_better=higher_is_better)
                if active_tracker is not None:
                    active_tracker.log(
                        f"[HPO] {hpo_trial.display_name} -> "
                        f"{primary_metric}={hpo_trial.mean_score:.4f} "
                        f"(engine={hpo_res['engine']}, {hpo_res['n_completed']} trials)",
                        level="ok",
                    )

    # Optional leak-free OOF Stacking/Blending Ensemble of top distinct base adapters (v2.4)
    if (
        req.enable_stacking
        and req.task_type in {"classification", "regression"}
        and time.monotonic() < deadline
    ):
        top_bases: list[TrialResult] = []
        seen_base: set[str] = set()
        for t in leaderboard:
            if (
                t.status == "ok"
                and t.adapter not in seen_base
                and t.adapter not in {"stacking_ensemble", "custom"}
            ):
                seen_base.add(t.adapter)
                top_bases.append(t)
            if len(top_bases) >= req.stacking_top_k:
                break

        if len(top_bases) >= 2:
            base_specs = [{"adapter": t.adapter, "params": t.hyperparameters} for t in top_bases]
            stack_hp: dict[str, Any] = {
                "mode": req.stacking_mode,
                "cv": 3,
                "base_models": base_specs,
            }
            if active_tracker is not None:
                names = [t.adapter for t in top_bases]
                active_tracker.log(
                    f"[Ensemble] Competing stacking_ensemble ({req.stacking_mode}) over {names}..."
                )
            st_t0 = time.perf_counter()
            sc_list, buckets, st_err = _eval_hp_on_splits(
                "stacking_ensemble", stack_hp, f"{run_prefix}_stacking"
            )
            st_elapsed = round(time.perf_counter() - st_t0, 3)
            if not st_err and sc_list:
                arr = np.asarray(sc_list, dtype=float)
                per_scheme = {k: round(float(np.mean(v)), 5) for k, v in buckets.items()}
                st_trial = TrialResult(
                    trial_id=f"stacking_ensemble__{req.stacking_mode}",
                    adapter="stacking_ensemble",
                    display_name=f"Stacking Ensemble ({'+'.join(t.adapter for t in top_bases)})",
                    family="Ensemble",
                    preset=req.stacking_mode,
                    hyperparameters=stack_hp,
                    primary_metric=primary_metric,
                    mean_score=round(float(np.mean(arr)), 5),
                    std_score=round(float(np.std(arr)), 5),
                    min_score=round(float(np.min(arr)), 5),
                    max_score=round(float(np.max(arr)), 5),
                    per_scheme_scores=per_scheme,
                    train_time_sec=st_elapsed,
                    status="ok",
                )
                trials.append(st_trial)
                leaderboard = _sort_leaderboard(trials, higher_is_better=higher_is_better)
                if active_tracker is not None:
                    active_tracker.log(
                        f"[Ensemble] {st_trial.display_name} -> "
                        f"{primary_metric}={st_trial.mean_score:.4f}",
                        level="ok",
                    )

    winner = next((t for t in leaderboard if t.status == "ok"), None)

    if active_tracker is not None:
        active_tracker.finish_stage(
            2,
            f"Completed {len(trials)} trials. Winner: "
            + (
                f"{winner.display_name} ({winner.preset}) "
                f"{primary_metric}={winner.mean_score:.4f} ± {winner.std_score:.4f}"
                if winner is not None
                else "none"
            ),
        )

    winner_config_path: str | None = None
    promotion_result: dict[str, Any] | None = None

    if winner is not None and req.promote_winner:
        from pipelines.train_promote_flow import train_promote_flow

        winner_run_id = f"{run_prefix}_winner_{winner.adapter}"
        winner_cfg = RunConfig(
            run_id=winner_run_id,
            model_id=req.model_id,
            adapter=winner.adapter,
            task_type=req.task_type,
            seed=req.seed,
            dataset=DatasetConfig(
                path=req.dataset_path,
                target_column=req.target_column,
                target_columns=req.target_columns,
                label_delimiter=req.label_delimiter,
                group_column=req.group_column,
                time_column=req.time_column,
                entity_id_column=req.entity_id_column,
                joins=req.joins,
                max_rows=req.max_rows,
                split_strategy=(
                    "time_series_split"
                    if req.time_column
                    else ("group_kfold" if req.group_column else "stratified_kfold")
                ),
                test_size=0.2,
                n_splits=5,
            ),
            cleaning=req.cleaning,
            feature_engineering=req.feature_engineering,
            feature_selection=req.feature_selection,
            hyperparameters=winner.hyperparameters,
            evaluation=EvaluationConfig(
                primary_metric=primary_metric,
                min_improvement=0.0,
                higher_is_better=higher_is_better,
                calibration=req.calibration,
                optimize_threshold=req.optimize_threshold,
                cost_matrix=req.cost_matrix,
                slice_columns=req.slice_columns,
                min_slice_score=req.min_slice_score,
                max_p99_latency_ms=req.max_p99_latency_ms,
            ),
            export=ExportConfig(
                format="joblib",
                bundle_dir=str(bundle_root),
                prod_dir=str(prod_root),
            ),
            mlflow=MLflowConfig(
                tracking_uri=tracking_uri,
                experiment_name=f"forgeml-{req.model_id}",
            ),
            hardware=HardwareConfig(device="auto"),
            metadata=RunMetadata(
                recommended_by="forgeml-auto-tournament",
                user_overrides={
                    "tournament_winner": winner.trial_id,
                    "tournament_mean_score": winner.mean_score,
                    "tournament_std_score": winner.std_score,
                    "split_schemes": list(req.split_schemes),
                },
            ),
        )
        saved = write_compiled_config(winner_cfg, output_dir=runs_config_dir)
        winner_config_path = str(saved)

        if active_tracker is not None:
            active_tracker.start_stage(
                3,
                f"Running final locked-test evaluation & gate for winner {winner.display_name}...",
            )
        promotion_result = train_promote_flow(
            winner_cfg,
            processed_root=processed_root,
            artifact_root=artifact_root,
            eval_root=eval_root,
            bundle_root=bundle_root,
            prod_root=prod_root,
        )

    return TournamentSummary(
        model_id=req.model_id,
        task_type=req.task_type,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        split_schemes=list(req.split_schemes),
        total_trials=len(candidates),
        completed_trials=sum(1 for t in trials if t.status == "ok"),
        elapsed_sec=round(time.monotonic() - start_mono, 2),
        leaderboard=leaderboard,
        winner=winner,
        winner_config_path=winner_config_path,
        promotion_result=promotion_result,
    )
