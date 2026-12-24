"""Dataset inspection, split detection, and data-issue profiler (Iteration 2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from forgeml.config import CleaningConfig
from forgeml.data.clean import (
    DUCKDB_LARGE_BYTES,
    CleaningPreview,
    count_exact_duplicates,
    discover_splits,
    get_dataset_row_count,
    is_remote_uri,
    load_dataframe,
    preview_cleaning,
)
from forgeml.data.features import FeatureAuditReport, audit_features
from forgeml.data.validate import check_split_leakage

SplitStatus = Literal["train_val_test", "train_test_only", "single_unsplit", "incomplete_splits"]
IssueSeverity = Literal["error", "warning", "info"]

GROUP_COLUMN_HINT_RE = re.compile(
    r"(^|_)(patient|subject|person|user|customer|entity|group|case|donor|mrn)_?id$",
    re.IGNORECASE,
)

SMALL_COHORT_THRESHOLD = 500
VERY_SMALL_CLASS_THRESHOLD = 30
IMBALANCE_RATIO_THRESHOLD = 0.20


class ColumnProfile(BaseModel):
    """Summary statistics for a single dataset column."""

    name: str
    dtype: str
    inferred_kind: Literal["numeric", "categorical", "text", "boolean", "datetime", "structured"]
    missing_count: int
    missing_ratio: float
    n_unique: int


class ProfileIssue(BaseModel):
    """Structured data-quality or split issue surfaced by the profiler."""

    severity: IssueSeverity
    code: str
    message: str


class DatasetProfile(BaseModel):
    """Complete dataset inspection report consumed by the recommender and wizard UI."""

    dataset_path: str
    file_format: str
    split_status: SplitStatus
    discovered_splits: dict[str, str] = Field(default_factory=dict)
    split_row_counts: dict[str, int] = Field(default_factory=dict)
    total_rows: int
    n_columns: int
    columns: list[ColumnProfile] = Field(default_factory=list)
    duplicate_rows: int = 0
    cross_split_duplicates: dict[str, int] = Field(default_factory=dict)
    cross_split_group_overlaps: dict[str, int] = Field(default_factory=dict)
    outliers_flagged: int = 0
    target_column: str | None = None
    group_column: str | None = None
    candidate_group_columns: list[str] = Field(default_factory=list)
    candidate_time_columns: list[str] = Field(default_factory=list)
    profiled_sample_rows: int | None = None
    class_distribution: dict[str, int] = Field(default_factory=dict)
    minority_class_ratio: float | None = None
    is_small_cohort: bool = False
    is_imbalanced: bool = False
    feature_audit: FeatureAuditReport = Field(default_factory=FeatureAuditReport)
    issues: list[ProfileIssue] = Field(default_factory=list)

    def has_issue(self, code: str) -> bool:
        return any(issue.code == code for issue in self.issues)


def _infer_column_kind(
    series: pd.Series,
) -> Literal["numeric", "categorical", "text", "boolean", "datetime", "structured"]:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    non_null = series.dropna()
    if non_null.empty:
        return "categorical"

    sample = non_null.iloc[:50]
    if any(isinstance(v, (list, dict)) for v in sample):
        return "structured"

    str_vals = sample.astype(str)
    avg_len = float(str_vals.str.len().mean())
    if avg_len >= 40 or (series.nunique(dropna=True) > 50 and avg_len >= 20):
        return "text"
    return "categorical"


def _detect_candidate_group_columns(df: pd.DataFrame, target_column: str | None) -> list[str]:
    candidates: list[str] = []
    n_rows = len(df)
    if n_rows < 2:
        return candidates

    for col in df.columns:
        if col == target_column:
            continue
        if GROUP_COLUMN_HINT_RE.search(col):
            try:
                n_unique = int(df[col].nunique(dropna=True))
            except TypeError:
                continue
            if 1 < n_unique < n_rows:
                candidates.append(col)
    return candidates


def _count_numeric_outliers(df: pd.DataFrame, exclude_cols: set[str]) -> int:
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols
    ]
    if not numeric_cols or df.empty:
        return 0
    mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        mask |= (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
    return int(mask.sum())


def profile_dataset(
    dataset_path: str | Path,
    target_column: str | None = None,
    group_column: str | None = None,
    train_path: str | None = None,
    val_path: str | None = None,
    test_path: str | None = None,
    max_rows: int | None = None,
) -> DatasetProfile:
    """Inspect a dataset file or split directory (with out-of-core sampling for multi-GB files)."""
    if is_remote_uri(dataset_path) and not train_path:
        discovered: dict[str, Path | str] = {"all": str(dataset_path)}
    else:
        discovered = discover_splits(
            dataset_path,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
        )
    issues: list[ProfileIssue] = []

    if "all" in discovered:
        split_status: SplitStatus = "single_unsplit"
        issues.append(
            ProfileIssue(
                severity="warning",
                code="missing_splits",
                message=(
                    "Single unsplit file detected (no train/val/test splits). "
                    "Configure a split policy before training."
                ),
            )
        )
    elif {"train", "val", "test"}.issubset(discovered.keys()):
        split_status = "train_val_test"
    elif {"train", "test"}.issubset(discovered.keys()):
        split_status = "train_test_only"
        issues.append(
            ProfileIssue(
                severity="warning",
                code="missing_val_split",
                message="Pre-split dataset has train and test splits, but no validation split.",
            )
        )
    else:
        split_status = "incomplete_splits"
        issues.append(
            ProfileIssue(
                severity="error",
                code="incomplete_splits",
                message=f"Incomplete split set discovered: {sorted(discovered.keys())}.",
            )
        )

    frames: dict[str, pd.DataFrame] = {}
    split_row_counts: dict[str, int] = {}
    sampled_rows_used: int | None = None
    for name, path in discovered.items():
        large_file = (
            isinstance(path, Path) and path.exists() and path.stat().st_size >= DUCKDB_LARGE_BYTES
        ) or is_remote_uri(path)
        eff_limit = max_rows if max_rows is not None else (50_000 if large_file else None)
        df_loaded = load_dataframe(path, max_rows=eff_limit)
        frames[name] = df_loaded
        if large_file and eff_limit is not None:
            exact_n = get_dataset_row_count(path)
            split_row_counts[name] = exact_n
            sampled_rows_used = (sampled_rows_used or 0) + len(df_loaded)
        else:
            split_row_counts[name] = len(df_loaded)

    combined = (
        frames["all"] if "all" in frames else pd.concat(list(frames.values()), ignore_index=True)
    )
    total_rows = sum(split_row_counts.values())
    sample_len = len(combined)

    first_file = next(iter(discovered.values()))
    file_format = Path(str(first_file).split("?")[0]).suffix.lower().lstrip(".") or "unknown"

    if sampled_rows_used is not None and total_rows > sampled_rows_used:
        issues.append(
            ProfileIssue(
                severity="info",
                code="out_of_core_sampled",
                message=(
                    f"Large dataset ({total_rows:,} total rows) profiled out-of-core on a "
                    f"{sampled_rows_used:,}-row sample via DuckDB/streaming."
                ),
            )
        )

    if total_rows == 0:
        issues.append(
            ProfileIssue(severity="error", code="empty_dataset", message="Dataset has 0 rows.")
        )

    # Column profiles & missingness
    col_profiles: list[ColumnProfile] = []
    cols_with_missing: list[str] = []
    for col in combined.columns:
        series = combined[col]
        missing_count = int(series.isna().sum())
        missing_ratio = float(missing_count / sample_len) if sample_len > 0 else 0.0
        try:
            n_unique = int(series.nunique(dropna=True))
        except TypeError:
            n_unique = int(series.dropna().astype(str).nunique())
        col_profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(series.dtype),
                inferred_kind=_infer_column_kind(series),
                missing_count=missing_count,
                missing_ratio=round(missing_ratio, 4),
                n_unique=n_unique,
            )
        )
        if missing_count > 0:
            cols_with_missing.append(str(col))

    if cols_with_missing:
        issues.append(
            ProfileIssue(
                severity="warning",
                code="missing_values",
                message=(
                    f"Missing values detected in {len(cols_with_missing)} column(s): "
                    f"{', '.join(cols_with_missing[:5])}"
                    + ("..." if len(cols_with_missing) > 5 else "")
                ),
            )
        )

    # Duplicates (within dataset and across pre-existing splits)
    duplicate_rows = count_exact_duplicates(combined)
    if duplicate_rows > 0:
        issues.append(
            ProfileIssue(
                severity="warning",
                code="duplicate_rows",
                message=f"Found {duplicate_rows} exact duplicate row(s) in dataset.",
            )
        )

    candidate_group_cols = _detect_candidate_group_columns(combined, target_column=target_column)
    effective_group = group_column or (candidate_group_cols[0] if candidate_group_cols else None)
    if candidate_group_cols and not group_column:
        issues.append(
            ProfileIssue(
                severity="info",
                code="potential_group_column",
                message=(
                    f"Repeated entity ID column(s) detected ({', '.join(candidate_group_cols)}). "
                    "Consider GroupKFold or grouped splitting to prevent entity leakage."
                ),
            )
        )

    cross_split_dups: dict[str, int] = {}
    cross_split_groups: dict[str, int] = {}
    if "all" not in frames and len(frames) > 1:
        cross_split_dups, cross_split_groups = check_split_leakage(
            frames, group_column=effective_group
        )
        for pair, count in cross_split_dups.items():
            issues.append(
                ProfileIssue(
                    severity="error",
                    code="cross_split_duplicate_leakage",
                    message=(
                        f"Cross-split duplicate leakage detected across {pair}: {count} row(s)."
                    ),
                )
            )
        for pair, count in cross_split_groups.items():
            issues.append(
                ProfileIssue(
                    severity="error",
                    code="cross_split_group_leakage",
                    message=(
                        f"Entity/group leakage on '{effective_group}' across {pair}: "
                        f"{count} overlapping group(s)."
                    ),
                )
            )

    # Small cohort detection
    is_small_cohort = 0 < total_rows < SMALL_COHORT_THRESHOLD
    if is_small_cohort:
        issues.append(
            ProfileIssue(
                severity="warning",
                code="small_cohort",
                message=(
                    f"Small dataset detected ({total_rows} rows < {SMALL_COHORT_THRESHOLD}). "
                    "Consider StratifiedKFold or GroupKFold instead of a single holdout split."
                ),
            )
        )

    # Target & class balance inspection
    class_dist: dict[str, int] = {}
    minority_ratio: float | None = None
    is_imbalanced = False
    if target_column:
        if target_column not in combined.columns:
            issues.append(
                ProfileIssue(
                    severity="error",
                    code="missing_target_column",
                    message=f"Target column '{target_column}' not found in dataset columns.",
                )
            )
        else:
            target_series = combined[target_column].dropna()
            try:
                counts = target_series.value_counts()
            except TypeError:
                counts = target_series.astype(str).value_counts()
            if 1 <= len(counts) <= 50:
                class_dist = {str(k): int(v) for k, v in counts.items()}
                if len(counts) >= 2 and len(target_series) > 0:
                    min_count = int(counts.min())
                    minority_ratio = round(min_count / len(target_series), 4)
                    if minority_ratio < IMBALANCE_RATIO_THRESHOLD:
                        is_imbalanced = True
                        issues.append(
                            ProfileIssue(
                                severity="warning",
                                code="class_imbalance",
                                message=(
                                    f"Class imbalance detected in '{target_column}' "
                                    f"(minority share {minority_ratio:.1%})."
                                ),
                            )
                        )
                    if min_count < VERY_SMALL_CLASS_THRESHOLD:
                        is_small_cohort = True
                        issues.append(
                            ProfileIssue(
                                severity="warning",
                                code="small_minority_class",
                                message=(
                                    f"Minority class in '{target_column}' has only "
                                    f"{min_count} sample(s)."
                                ),
                            )
                        )

    protected = {c for c in (target_column, group_column) if c}
    outliers_flagged = _count_numeric_outliers(combined, exclude_cols=protected)
    if outliers_flagged > 0:
        issues.append(
            ProfileIssue(
                severity="info",
                code="outliers_detected",
                message=f"IQR scan flagged {outliers_flagged} row(s) with numeric outlier values.",
            )
        )

    feat_audit = audit_features(combined, exclude_columns=protected)
    if feat_audit.constant_columns:
        issues.append(
            ProfileIssue(
                severity="warning",
                code="constant_features",
                message=(
                    f"Constant/zero-variance column(s) detected: "
                    f"{', '.join(feat_audit.constant_columns[:5])} (will be auto-dropped)."
                ),
            )
        )
    if feat_audit.high_correlation_pairs:
        top_pair = feat_audit.high_correlation_pairs[0]
        issues.append(
            ProfileIssue(
                severity="info",
                code="collinear_features",
                message=(
                    f"{len(feat_audit.high_correlation_pairs)} highly correlated feature pair(s) "
                    f"(e.g., {top_pair['col_a']} & {top_pair['col_b']} r={top_pair['corr']}). "
                    "Consider correlation filtering or feature selection."
                ),
            )
        )
    if feat_audit.skewed_columns:
        issues.append(
            ProfileIssue(
                severity="info",
                code="skewed_features",
                message=(
                    f"{len(feat_audit.skewed_columns)} heavily skewed numeric column(s) detected; "
                    "log1p or yeo_johnson transform available for linear/neural models."
                ),
            )
        )
    if feat_audit.text_columns:
        issues.append(
            ProfileIssue(
                severity="info",
                code="free_text_features",
                message=(
                    f"Free-text / multilingual column(s) detected: "
                    f"{', '.join(feat_audit.text_columns[:5])}. "
                    "ForgeML will automatically featurize via TF-IDF (word+char) or GPU embeddings."
                ),
            )
        )
    if feat_audit.datetime_columns:
        issues.append(
            ProfileIssue(
                severity="info",
                code="datetime_columns",
                message=(
                    f"Datetime column(s) detected: {', '.join(feat_audit.datetime_columns[:5])}. "
                    "Set time_column + time_series_split for causal forecasting / temporal tasks."
                ),
            )
        )

    return DatasetProfile(
        dataset_path=str(dataset_path),
        file_format=file_format,
        split_status=split_status,
        discovered_splits={k: str(v) for k, v in discovered.items()},
        split_row_counts=split_row_counts,
        total_rows=total_rows,
        n_columns=len(combined.columns),
        columns=col_profiles,
        duplicate_rows=duplicate_rows,
        cross_split_duplicates=cross_split_dups,
        cross_split_group_overlaps=cross_split_groups,
        outliers_flagged=outliers_flagged,
        target_column=target_column,
        group_column=group_column,
        candidate_group_columns=candidate_group_cols,
        candidate_time_columns=feat_audit.datetime_columns,
        profiled_sample_rows=sampled_rows_used,
        class_distribution=class_dist,
        minority_class_ratio=minority_ratio,
        is_small_cohort=is_small_cohort,
        is_imbalanced=is_imbalanced,
        feature_audit=feat_audit,
        issues=issues,
    )


def preview_dataset_cleaning(
    dataset_path: str | Path,
    cleaning: CleaningConfig,
    target_column: str | None = None,
    group_column: str | None = None,
    train_path: str | None = None,
    val_path: str | None = None,
    test_path: str | None = None,
    max_rows: int | None = None,
) -> dict[str, CleaningPreview]:
    """Preview Stage 1 cleaning row counts across discovered splits without mutating files."""
    if is_remote_uri(dataset_path) and not train_path:
        discovered: dict[str, Path | str] = {"all": str(dataset_path)}
    else:
        discovered = discover_splits(
            dataset_path,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
        )
    previews: dict[str, CleaningPreview] = {}
    for name, path in discovered.items():
        large_file = (
            isinstance(path, Path) and path.exists() and path.stat().st_size >= DUCKDB_LARGE_BYTES
        ) or is_remote_uri(path)
        eff_limit = max_rows if max_rows is not None else (50_000 if large_file else None)
        df = load_dataframe(path, max_rows=eff_limit)
        previews[name] = preview_cleaning(
            df,
            cleaning=cleaning,
            target_column=target_column,
            group_column=group_column,
        )
    return previews


def profile_summary_dict(profile: DatasetProfile) -> dict[str, Any]:
    """Return a JSON-serializable summary of a DatasetProfile."""
    return profile.model_dump(mode="json")
