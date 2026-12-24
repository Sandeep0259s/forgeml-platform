"""Pydantic configuration schema and YAML loader for ForgeML runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AdapterName = str
TaskType = Literal[
    "classification",
    "multilabel_classification",
    "regression",
    "anomaly_detection",
    "clustering",
    "learning_to_rank",
    "text_generation",
    "image_classification",
    "image_regression",
    "multimodal_classification",
    "multimodal_regression",
]
SplitStrategy = Literal[
    "train_val_test",
    "stratified_kfold",
    "group_kfold",
    "time_series_split",
    "pre_split",
]
MissingStrategy = Literal["none", "drop", "median", "mean", "most_frequent"]
ScalingStrategy = Literal["auto", "none", "standard", "robust", "minmax"]
SkewTransform = Literal["none", "log1p", "yeo_johnson"]
CategoricalEncoding = Literal["onehot", "ordinal", "frequency"]
TextStrategy = Literal["auto", "tfidf", "tfidf_char", "embeddings", "none"]
FeatureSelectionMethod = Literal["none", "mutual_info", "l1", "model_importance"]
CalibrationMethod = Literal["none", "sigmoid", "isotonic"]
ExportFormat = Literal["joblib", "onnx", "gguf", "torchscript"]

ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$"

TABULAR_ADAPTERS: tuple[str, ...] = (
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
    "catboost",
    "mlp",
    "stacking_ensemble",
    "custom",
    "xgboost_clf",
    "lightgbm_clf",
)

ANOMALY_ADAPTERS: tuple[str, ...] = (
    "isolation_forest",
    "lof",
    "one_class_svm",
    "autoencoder",
)

CLUSTERING_ADAPTERS: tuple[str, ...] = (
    "kmeans",
    "hdbscan",
    "gmm",
)

RANKING_ADAPTERS: tuple[str, ...] = (
    "xgb_ranker",
    "lgbm_ranker",
    "catboost_ranker",
    "sklearn_ranker",
)

VISION_ADAPTERS: tuple[str, ...] = ("timm_vision",)

MULTIMODAL_ADAPTERS: tuple[str, ...] = ("multimodal_fusion",)

ALL_STRUCTURED_ADAPTERS: tuple[str, ...] = (
    TABULAR_ADAPTERS
    + ANOMALY_ADAPTERS
    + CLUSTERING_ADAPTERS
    + RANKING_ADAPTERS
    + VISION_ADAPTERS
    + MULTIMODAL_ADAPTERS
)


class TableJoinConfig(BaseModel):
    """Declarative relational join (and optional 1-to-many aggregation) for multi-table datasets."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, description="Secondary table path (CSV/TSV/Parquet).")
    left_on: str = Field(..., min_length=1, description="Join key column in the primary table.")
    right_on: str = Field(..., min_length=1, description="Join key column in the secondary table.")
    how: Literal["left", "inner"] = "left"
    prefix: str | None = Field(
        default=None, description="Optional prefix added to joined columns to prevent collisions."
    )
    aggregations: dict[
        str, list[Literal["count", "sum", "mean", "min", "max", "std", "nunique"]]
    ] = Field(
        default_factory=dict,
        description="Optional per-column aggregations computed grouped by right_on before joining.",
    )


class DatasetConfig(BaseModel):
    """Dataset location, target/text fields, and split policy configuration."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1, description="Path to raw dataset file or directory.")
    target_column: str | None = Field(
        default=None,
        min_length=1,
        description="Target column or response field (or delimited labels for multilabel).",
    )
    target_columns: list[str] = Field(
        default_factory=list,
        description="Multiple binary target columns for multilabel_classification.",
    )
    label_delimiter: str = Field(
        default=",",
        min_length=1,
        description="Delimiter when multilabel targets are stored in a single target_column.",
    )
    prompt_column: str | None = Field(
        default=None,
        min_length=1,
        description="Prompt/instruction column for text_generation datasets.",
    )
    messages_column: str | None = Field(
        default=None,
        min_length=1,
        description="Chat messages column (role/content list) for text_generation datasets.",
    )
    group_column: str | None = Field(
        default=None,
        min_length=1,
        description="Optional entity/patient ID column to prevent group leakage across splits.",
    )
    time_column: str | None = Field(
        default=None,
        min_length=1,
        description="Optional timestamp/date column for chronological splits and causal lags.",
    )
    entity_id_column: str | None = Field(
        default=None,
        min_length=1,
        description="Optional entity/series ID column for grouped panel time-series lags.",
    )
    image_column: str | None = Field(
        default=None,
        min_length=1,
        description="Optional column of local image paths for vision/multimodal tasks.",
    )
    joins: list[TableJoinConfig] = Field(
        default_factory=list,
        description="Optional secondary tables declaratively joined onto the primary table.",
    )
    max_rows: int | None = Field(
        default=None,
        ge=10,
        description="Optional out-of-core row cap (DuckDB/Polars sampling for multi-GB datasets).",
    )
    split_strategy: SplitStrategy = Field(default="train_val_test")
    train_path: str | None = Field(
        default=None,
        min_length=1,
        description="Explicit training split path when split_strategy is 'pre_split'.",
    )
    val_path: str | None = Field(
        default=None,
        min_length=1,
        description="Optional explicit validation split path when split_strategy is 'pre_split'.",
    )
    test_path: str | None = Field(
        default=None,
        min_length=1,
        description="Optional explicit test split path when split_strategy is 'pre_split'.",
    )
    test_size: float = Field(default=0.2, gt=0.0, lt=0.9)
    val_size: float = Field(default=0.1, ge=0.0, lt=0.9)
    n_splits: int = Field(default=5, ge=2, le=20)

    @model_validator(mode="after")
    def _validate_splits(self) -> DatasetConfig:
        if self.split_strategy == "train_val_test" and (self.test_size + self.val_size) >= 1.0:
            raise ValueError("test_size + val_size must be strictly less than 1.0.")
        if self.split_strategy == "group_kfold" and not self.group_column:
            raise ValueError("group_column is required when split_strategy is 'group_kfold'.")
        if self.split_strategy == "time_series_split" and not self.time_column:
            raise ValueError("time_column is required when split_strategy is 'time_series_split'.")
        if self.split_strategy != "pre_split" and any(
            (self.train_path, self.val_path, self.test_path)
        ):
            raise ValueError(
                "train_path/val_path/test_path can only be set when split_strategy is 'pre_split'."
            )
        return self


class CleaningConfig(BaseModel):
    """Reproducible data-cleaning options compiled by the wizard.

    Row-level deduplication and column drops execute in Stage 1 before splitting.
    Imputation (`missing_strategy` other than `none`/`drop`) and outlier clipping are
    fit strictly on the training split inside Stage 2's bundled preprocessor.
    """

    model_config = ConfigDict(extra="forbid")

    drop_duplicates: bool = True
    missing_strategy: MissingStrategy = "median"
    drop_columns: list[str] = Field(default_factory=list)
    clip_outliers_iqr: bool = False


class FeatureEngineeringConfig(BaseModel):
    """Leak-free feature transformation options fit strictly on the training split."""

    model_config = ConfigDict(extra="forbid")

    scaling: ScalingStrategy = "auto"
    skew_transform: SkewTransform = "none"
    categorical_encoding: CategoricalEncoding = "onehot"
    rare_category_min_freq: float = Field(default=0.01, ge=0.0, lt=0.5)
    extract_datetime: bool = True
    cyclical_datetime: bool = True
    add_missing_indicators: bool = False
    text_strategy: TextStrategy = "auto"
    text_columns: list[str] = Field(default_factory=list)
    text_svd_components: int = Field(default=24, ge=2, le=256)
    text_embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    time_lags: list[int] = Field(default_factory=list)
    rolling_windows: list[int] = Field(default_factory=list)


class FeatureSelectionConfig(BaseModel):
    """Leak-free feature filtering and selection options fit strictly on the training split."""

    model_config = ConfigDict(extra="forbid")

    drop_constant: bool = True
    max_missing_ratio: float = Field(default=0.6, gt=0.0, le=1.0)
    max_correlation: float | None = Field(default=None, gt=0.5, lt=1.0)
    method: FeatureSelectionMethod = "none"
    top_k: int | None = Field(default=None, ge=1)
    cumulative_importance: float | None = Field(default=None, gt=0.1, le=1.0)
    include_features: list[str] = Field(default_factory=list)
    exclude_features: list[str] = Field(default_factory=list)


class CostMatrixConfig(BaseModel):
    """Asymmetric business cost/benefit matrix for binary classification."""

    model_config = ConfigDict(extra="forbid")

    fp_cost: float = Field(default=1.0, ge=0.0)
    fn_cost: float = Field(default=1.0, ge=0.0)
    tp_benefit: float = Field(default=0.0, ge=0.0)
    tn_benefit: float = Field(default=0.0, ge=0.0)


class EvaluationConfig(BaseModel):
    """Evaluation metric, calibration, threshold tuning, slicing, OOD & gate configuration."""

    model_config = ConfigDict(extra="forbid")

    primary_metric: str = Field(default="f1_macro", min_length=1)
    min_improvement: float = Field(default=0.0, ge=0.0)
    higher_is_better: bool = True
    calibration: CalibrationMethod = "none"
    optimize_threshold: bool = False
    threshold_metric: str | None = None
    cost_matrix: CostMatrixConfig | None = None
    slice_columns: list[str] = Field(default_factory=list)
    min_slice_score: float | None = None
    max_p99_latency_ms: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional p99 single-row inference latency SLA ceiling in milliseconds.",
    )
    ood_detection: bool = True


class ExportConfig(BaseModel):
    """Self-contained model bundle export configuration."""

    model_config = ConfigDict(extra="forbid")

    format: ExportFormat = "joblib"
    bundle_dir: str = "artifacts/bundles"
    prod_dir: str = "prod"
    llama_cpp_dir: str | None = Field(
        default=None,
        description="Optional local llama.cpp directory for GGUF conversion.",
    )


class MLflowConfig(BaseModel):
    """MLflow local tracking configuration."""

    model_config = ConfigDict(extra="forbid")

    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "forgeml-default"


class HardwareConfig(BaseModel):
    """Target local hardware hints for VRAM-safe scheduling."""

    model_config = ConfigDict(extra="forbid")

    device: Literal["auto", "cpu", "cuda"] = "auto"
    vram_gb: float = Field(default=12.0, gt=0.0)


class RunMetadata(BaseModel):
    """Audit metadata captured by the Guided Setup Wizard."""

    model_config = ConfigDict(extra="forbid")

    recommended_by: str = "manual"
    user_overrides: dict[str, Any] = Field(default_factory=dict)
    cleaning_plan_summary: dict[str, Any] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Root ForgeML run specification compiled to YAML."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, pattern=ID_PATTERN)
    model_id: str = Field(
        ...,
        min_length=1,
        pattern=ID_PATTERN,
        description="Logical product/model identifier for prod/<model_id>/ isolation and serving.",
    )
    adapter: AdapterName = Field(..., min_length=1, pattern=ID_PATTERN)
    task_type: TaskType = "classification"
    dry_run: bool = False
    seed: int = Field(default=42, ge=0)
    dataset: DatasetConfig
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    feature_engineering: FeatureEngineeringConfig = Field(default_factory=FeatureEngineeringConfig)
    feature_selection: FeatureSelectionConfig = Field(default_factory=FeatureSelectionConfig)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    metadata: RunMetadata = Field(default_factory=RunMetadata)

    @model_validator(mode="after")
    def _validate_task_dataset(self) -> RunConfig:
        if self.task_type == "text_generation":
            has_messages = bool(self.dataset.messages_column)
            has_prompt_target = bool(self.dataset.prompt_column and self.dataset.target_column)
            if not (has_messages or has_prompt_target):
                raise ValueError(
                    "text_generation datasets require either 'messages_column' or both "
                    "'prompt_column' and 'target_column'."
                )
        elif self.task_type == "multilabel_classification":
            if not self.dataset.target_column and not self.dataset.target_columns:
                raise ValueError(
                    "multilabel_classification requires either 'target_column' "
                    "(delimited labels) or 'target_columns' (list of binary label columns)."
                )
        elif self.task_type in {"anomaly_detection", "clustering"}:
            # Target column is optional (unsupervised); if supplied, used only for evaluation.
            return self
        elif self.task_type == "learning_to_rank":
            if not self.dataset.target_column or not self.dataset.group_column:
                raise ValueError(
                    "learning_to_rank requires both 'target_column' (relevance) and "
                    "'group_column' (query/session ID)."
                )
        elif not self.dataset.target_column:
            raise ValueError(f"target_column is required for task_type '{self.task_type}'.")
        return self


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, base_path: str | Path | None = None) -> RunConfig:
    """Load and validate a ForgeML run YAML file, optionally inheriting defaults from base_path."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw_run = yaml.safe_load(fh) or {}

    if not isinstance(raw_run, dict):
        raise ValueError(f"Config YAML must be a mapping, got {type(raw_run).__name__}.")

    merged: dict[str, Any] = raw_run
    if base_path is not None and Path(base_path).exists():
        with Path(base_path).open("r", encoding="utf-8") as fh:
            raw_base = yaml.safe_load(fh) or {}
        if isinstance(raw_base, dict):
            inherited = {k: raw_base[k] for k in ("seed", "mlflow", "hardware") if k in raw_base}
            merged = _deep_merge(inherited, raw_run)

    return RunConfig.model_validate(merged)
