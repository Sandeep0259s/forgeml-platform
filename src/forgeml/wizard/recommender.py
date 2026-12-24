"""Hardware-aware hyperparameter & policy recommender for 12 GB VRAM / 32 GB RAM (Iteration 2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from forgeml.config import (
    TABULAR_ADAPTERS,
    AdapterName,
    CleaningConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    FeatureSelectionConfig,
    SplitStrategy,
    TaskType,
)
from forgeml.data.features import SCALE_SENSITIVE_ADAPTERS
from forgeml.trainers.tabular_trainer import TABULAR_MODEL_CATALOG, canonical_adapter_name
from forgeml.wizard.profiler import DatasetProfile

RECOMMENDER_VERSION = "forgeml-heuristic-v1"


class RecommendationBundle(BaseModel):
    """Recommended split, cleaning, hyperparameter, eval, and export settings with rationales."""

    recommended_by: str = RECOMMENDER_VERSION
    adapter: AdapterName
    task_type: TaskType
    split_strategy: SplitStrategy
    test_size: float = 0.2
    val_size: float = 0.1
    n_splits: int = 5
    suggested_group_column: str | None = None
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    feature_engineering: FeatureEngineeringConfig = Field(default_factory=FeatureEngineeringConfig)
    feature_selection: FeatureSelectionConfig = Field(default_factory=FeatureSelectionConfig)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    rationales: dict[str, str] = Field(default_factory=dict)


def recommend_configuration(
    profile: DatasetProfile,
    adapter: AdapterName,
    task_type: TaskType = "classification",
    vram_gb: float = 12.0,
) -> RecommendationBundle:
    """Suggest split policy, cleaning plan, hyperparameters, and eval gate from profile + VRAM."""
    rationales: dict[str, str] = {}

    # 1. Split strategy recommendation
    suggested_group = profile.group_column or (
        profile.candidate_group_columns[0] if profile.candidate_group_columns else None
    )
    split_strategy: SplitStrategy = "train_val_test"
    test_size = 0.2
    val_size = 0.1
    n_splits = 5

    if profile.split_status in {"train_val_test", "train_test_only"}:
        split_strategy = "pre_split"
        rationales["split_strategy"] = (
            f"Pre-existing splits detected ({', '.join(sorted(profile.discovered_splits))}); "
            "preserving existing split boundaries."
        )
    elif suggested_group:
        split_strategy = "group_kfold" if profile.is_small_cohort else "train_val_test"
        rationales["split_strategy"] = (
            f"Entity/group column '{suggested_group}' detected; using {split_strategy} "
            "to prevent group leakage across splits."
        )
    elif profile.is_small_cohort and task_type == "classification":
        split_strategy = "stratified_kfold"
        n_splits = 3 if profile.total_rows < 150 else 5
        rationales["split_strategy"] = (
            f"Small cohort ({profile.total_rows} rows); Stratified {n_splits}-Fold CV reduces "
            "validation variance compared to a single small holdout split."
        )
    else:
        if adapter == "qlora_sft":
            test_size = 0.1
            val_size = 0.1
        rationales["split_strategy"] = (
            f"Sufficient dataset size ({profile.total_rows} rows); defaulting to train/val/test."
        )

    # 2. Cleaning plan recommendation
    has_missing = any(col.missing_count > 0 for col in profile.columns)
    if adapter == "qlora_sft":
        missing_strategy = "drop" if has_missing else "none"
        rationales["cleaning.missing_strategy"] = (
            "Text/instruction rows with missing prompts/responses should be dropped."
        )
    else:
        missing_strategy = "median" if has_missing else "none"
        rationales["cleaning.missing_strategy"] = (
            "Median/frequent imputation (fit strictly on train split in Stage 2) preserves rows "
            "without leaking validation statistics."
            if has_missing
            else "No missing values detected."
        )

    cleaning = CleaningConfig(
        drop_duplicates=profile.duplicate_rows > 0,
        missing_strategy=missing_strategy,
        drop_columns=[],
        clip_outliers_iqr=False,
    )
    if profile.duplicate_rows > 0:
        rationales["cleaning.drop_duplicates"] = (
            f"Detected {profile.duplicate_rows} exact duplicate row(s); enabling deduplication."
        )

    # 3. Feature engineering & selection recommendations (zero-leakage)
    canon = canonical_adapter_name(adapter)
    audit = profile.feature_audit
    needs_scale = canon in SCALE_SENSITIVE_ADAPTERS
    scaling = (
        "robust"
        if (needs_scale and profile.outliers_flagged > 0)
        else ("standard" if needs_scale else "none")
    )
    skew_transform = "yeo_johnson" if (needs_scale and len(audit.skewed_columns) > 0) else "none"
    feature_engineering = FeatureEngineeringConfig(
        scaling=scaling,  # type: ignore[arg-type]
        skew_transform=skew_transform,  # type: ignore[arg-type]
        categorical_encoding="onehot",
        extract_datetime=True,
        add_missing_indicators=has_missing and adapter in TABULAR_ADAPTERS,
    )
    if needs_scale:
        rationales["feature_engineering.scaling"] = (
            f"Adapter '{adapter}' is scale-sensitive; enabling train-only '{scaling}' scaling."
        )

    max_corr = 0.95 if (len(audit.high_correlation_pairs) > 0 and needs_scale) else None
    feat_sel_method = (
        "model_importance" if (profile.n_columns > 25 and adapter in TABULAR_ADAPTERS) else "none"
    )
    feature_selection = FeatureSelectionConfig(
        drop_constant=True,
        max_missing_ratio=0.6,
        max_correlation=max_corr,
        method=feat_sel_method,  # type: ignore[arg-type]
        cumulative_importance=0.95 if feat_sel_method == "model_importance" else None,
    )
    if max_corr is not None:
        rationales["feature_selection.max_correlation"] = (
            f"Detected {len(audit.high_correlation_pairs)} collinear pair(s); "
            "filtering redundant features with |r| >= 0.95 on train split."
        )
    if feat_sel_method != "none":
        rationales["feature_selection.method"] = (
            f"Wide feature space ({profile.n_columns} cols); selecting features explaining "
            "95% cumulative importance on train split."
        )

    # 4. Adapter-specific hyperparameters, evaluation, and export
    if adapter in TABULAR_ADAPTERS:
        if canon in {"xgboost", "lightgbm"}:
            hparams, hparam_notes = _recommend_tabular_hparams(profile, adapter, vram_gb)
            rationales.update(hparam_notes)
        else:
            spec = TABULAR_MODEL_CATALOG.get(canon)
            hparams = dict(spec.presets["default"]) if spec else {}
            rationales["hyperparameters"] = (
                f"Using curated '{canon}' preset calibrated for {profile.total_rows} rows."
            )

        if task_type == "regression":
            evaluation = EvaluationConfig(
                primary_metric="rmse",
                min_improvement=0.005,
                higher_is_better=False,
            )
            rationales["evaluation.primary_metric"] = "Regression task; gating on lower RMSE."
        elif task_type == "multilabel_classification":
            evaluation = EvaluationConfig(
                primary_metric="f1_macro",
                min_improvement=0.005,
                higher_is_better=True,
            )
            rationales["evaluation.primary_metric"] = (
                "Multi-label classification; gating on macro F1 across all labels."
            )
        elif profile.is_imbalanced and len(profile.class_distribution) == 2:
            evaluation = EvaluationConfig(
                primary_metric="pr_auc",
                min_improvement=0.005,
                higher_is_better=True,
            )
            rationales["evaluation.primary_metric"] = (
                "Imbalanced binary target; PR-AUC is more informative than accuracy."
            )
        else:
            evaluation = EvaluationConfig(
                primary_metric="f1_macro",
                min_improvement=0.005,
                higher_is_better=True,
            )
            rationales["evaluation.primary_metric"] = (
                "Classification task; gating on F1-macro across classes."
            )
        export = ExportConfig(
            format="onnx" if canon in {"xgboost", "linear", "random_forest"} else "joblib"
        )
        rationales["export.format"] = f"Bundling self-contained {export.format} artifact."

    elif adapter == "qlora_sft":
        hparams, hparam_notes = _recommend_qlora_hparams(profile, vram_gb)
        rationales.update(hparam_notes)
        evaluation = EvaluationConfig(
            primary_metric="eval_loss",
            min_improvement=0.01,
            higher_is_better=False,
        )
        rationales["evaluation.primary_metric"] = (
            "eval_loss provides a smooth, reliable promotion gate for generative SFT."
        )
        export = ExportConfig(format="gguf")
        rationales["export.format"] = (
            "Export merged HF/LoRA weights + optional GGUF conversion for llama.cpp serving."
        )

    else:  # timm_vision
        usable_vram = max(vram_gb - 2.0, 2.0)
        batch_size = 32 if usable_vram >= 10.0 else (16 if usable_vram >= 6.0 else 8)
        hparams = {
            "backbone": "convnext_tiny",
            "image_size": 224,
            "batch_size": batch_size,
            "learning_rate": 3e-4,
            "epochs": 15 if profile.is_small_cohort else 10,
            "mixed_precision": "bf16" if vram_gb >= 8.0 else "fp16",
        }
        rationales["hyperparameters.batch_size"] = (
            f"Sized to {batch_size} for ~{usable_vram:.1f} GB usable VRAM (after OS overhead)."
        )
        evaluation = EvaluationConfig(
            primary_metric="f1_macro",
            min_improvement=0.005,
            higher_is_better=True,
        )
        export = ExportConfig(format="onnx")

    return RecommendationBundle(
        recommended_by=RECOMMENDER_VERSION,
        adapter=adapter,
        task_type=task_type,
        split_strategy=split_strategy,
        test_size=test_size,
        val_size=val_size,
        n_splits=n_splits,
        suggested_group_column=suggested_group,
        cleaning=cleaning,
        feature_engineering=feature_engineering,
        feature_selection=feature_selection,
        hyperparameters=hparams,
        evaluation=evaluation,
        export=export,
        rationales=rationales,
    )


def _recommend_tabular_hparams(
    profile: DatasetProfile,
    adapter: AdapterName,
    vram_gb: float,
) -> tuple[dict[str, Any], dict[str, str]]:
    rows = profile.total_rows
    notes: dict[str, str] = {}

    if rows < 1_000:
        hparams: dict[str, Any] = {
            "n_estimators": 150,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
        }
        notes["hyperparameters.max_depth"] = (
            f"Small dataset ({rows} rows): shallower trees (depth=4) + L2 regularization curb "
            "overfitting."
        )
    elif rows <= 50_000:
        hparams = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
        notes["hyperparameters.n_estimators"] = (
            f"Medium dataset ({rows} rows): balanced depth=6, 300 trees."
        )
    else:
        hparams = {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
        if adapter == "xgboost_clf":
            hparams["tree_method"] = "hist"
            if vram_gb >= 6.0:
                hparams["device"] = "cuda"
        notes["hyperparameters.n_estimators"] = (
            f"Large dataset ({rows} rows): hist mode with deeper trees (depth=8, lr=0.03)."
        )

    if profile.is_imbalanced and len(profile.class_distribution) == 2:
        counts = sorted(profile.class_distribution.values())
        if counts[0] > 0:
            ratio = round(counts[1] / counts[0], 2)
            if adapter == "xgboost_clf":
                hparams["scale_pos_weight"] = ratio
                notes["hyperparameters.scale_pos_weight"] = (
                    f"Binary class imbalance detected; setting scale_pos_weight={ratio}."
                )
            else:
                hparams["class_weight"] = "balanced"
                notes["hyperparameters.class_weight"] = (
                    "Class imbalance detected; enabling balanced class weights."
                )

    return hparams, notes


def _recommend_qlora_hparams(
    profile: DatasetProfile,
    vram_gb: float,
) -> tuple[dict[str, Any], dict[str, str]]:
    notes: dict[str, str] = {}
    usable_vram = max(vram_gb - 1.5, 2.0)

    if usable_vram < 7.0:
        base_model = "Qwen/Qwen2.5-1.5B-Instruct"
        lora_r = 8
        max_seq_length = 512
        batch_size = 1
        grad_accum = 8
        notes["hyperparameters.base_model"] = (
            f"Constrained VRAM ({vram_gb:.1f} GB): 1.5B 4-bit QLoRA, seq=512, bs=1."
        )
    elif usable_vram <= 12.0:
        base_model = "Qwen/Qwen2.5-1.5B-Instruct"
        lora_r = 16
        max_seq_length = 1024
        batch_size = 2
        grad_accum = 4
        notes["hyperparameters.base_model"] = (
            f"Calibrated for RTX 5070 Ti ({vram_gb:.1f} GB VRAM, ~{usable_vram:.1f} GB usable): "
            "1.5B-3B 4-bit QLoRA sweet spot with gradient checkpointing."
        )
    else:
        base_model = "Qwen/Qwen2.5-3B-Instruct"
        lora_r = 16
        max_seq_length = 2048
        batch_size = 4
        grad_accum = 2
        notes["hyperparameters.base_model"] = (
            f"High VRAM headroom ({vram_gb:.1f} GB): 3B 4-bit QLoRA with seq=2048."
        )

    epochs = 5 if profile.total_rows < 500 else 3
    if profile.total_rows < 500:
        notes["hyperparameters.num_train_epochs"] = (
            f"Small instruction set ({profile.total_rows} samples): 5 epochs for convergence."
        )

    hparams: dict[str, Any] = {
        "base_model": base_model,
        "load_in_4bit": True,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lora_dropout": 0.05,
        "max_seq_length": max_seq_length,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": 2e-4,
        "num_train_epochs": epochs,
        "gradient_checkpointing": True,
    }
    return hparams, notes
