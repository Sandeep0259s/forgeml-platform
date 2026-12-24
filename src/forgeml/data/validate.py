"""Schema, duplicate-hash, and group/patient leakage validation checks (Iteration 2)."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from forgeml.config import RunConfig
from forgeml.data.clean import (
    CleaningPreview,
    add_causal_time_features,
    apply_stage1_cleaning,
    discover_splits,
    is_remote_uri,
    load_dataframe,
    split_dataframe,
)
from forgeml.data.relational import apply_relational_joins


class DataValidationError(ValueError):
    """Raised when Stage 1 schema or split-leakage validation fails."""

    def __init__(self, message: str, issues: list[str] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or [message]


class ValidationReport(BaseModel):
    """Structured Stage 1 audit report logged to MLflow and saved with processed data."""

    passed: bool
    dataset_hash: str
    dvc_tracked: bool = False
    split_strategy: str
    row_counts: dict[str, int] = Field(default_factory=dict)
    schema_columns: list[str] = Field(default_factory=list)
    duplicate_overlap_counts: dict[str, int] = Field(default_factory=dict)
    group_overlap_counts: dict[str, int] = Field(default_factory=dict)
    cleaning_summary: dict[str, Any] = Field(default_factory=dict)
    processed_paths: dict[str, str] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def compute_dataset_hash(paths: list[Path]) -> tuple[str, bool]:
    """Return (hash, dvc_tracked) using a .dvc pointer MD5 when available, else SHA-256."""
    sorted_paths = sorted({p.resolve() for p in paths})
    for candidate in sorted_paths:
        dvc_file = Path(f"{candidate}.dvc")
        if dvc_file.exists():
            try:
                meta = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
                outs = meta.get("outs") or []
                if outs and isinstance(outs[0], dict) and outs[0].get("md5"):
                    return f"dvc:{outs[0]['md5']}", True
            except Exception:
                pass

    # Also check parent directory .dvc pointer (e.g., data/raw/my_dataset.dvc)
    if sorted_paths:
        parent_dvc = Path(f"{sorted_paths[0].parent}.dvc")
        if parent_dvc.exists():
            try:
                meta = yaml.safe_load(parent_dvc.read_text(encoding="utf-8")) or {}
                outs = meta.get("outs") or []
                if outs and isinstance(outs[0], dict) and outs[0].get("md5"):
                    return f"dvc:{outs[0]['md5']}", True
            except Exception:
                pass

    digest = hashlib.sha256()
    for path in sorted_paths:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
    return f"sha256:{digest.hexdigest()[:16]}", False


def _normalize_value(val: Any) -> Any:
    if isinstance(val, (list, dict)):
        return val
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, np.generic):
        return val.item()
    return val


def compute_row_hashes(
    df: pd.DataFrame,
    exclude_cols: set[str] | None = None,
) -> set[str]:
    """Compute deterministic SHA-256 hashes for every row in a DataFrame."""
    excluded = exclude_cols or set()
    cols = sorted(c for c in df.columns if c not in excluded)
    hashes: set[str] = set()
    for record in df[cols].to_dict(orient="records"):
        normalized = {k: _normalize_value(v) for k, v in record.items()}
        payload = json.dumps(normalized, sort_keys=True, default=str).encode("utf-8")
        hashes.add(hashlib.sha256(payload).hexdigest())
    return hashes


def check_split_leakage(
    splits: dict[str, pd.DataFrame],
    group_column: str | None = None,
    exclude_cols: set[str] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Detect exact duplicate rows and overlapping group IDs across any pair of splits."""
    excluded = set(exclude_cols or set()) | {"cv_fold"}
    split_hashes = {
        name: compute_row_hashes(frame, exclude_cols=excluded) for name, frame in splits.items()
    }
    duplicate_overlaps: dict[str, int] = {}
    group_overlaps: dict[str, int] = {}

    for left_name, right_name in combinations(sorted(splits.keys()), 2):
        pair_key = f"{left_name}_vs_{right_name}"
        dup_count = len(split_hashes[left_name].intersection(split_hashes[right_name]))
        if dup_count > 0:
            duplicate_overlaps[pair_key] = dup_count

        if (
            group_column
            and group_column in splits[left_name].columns
            and group_column in splits[right_name].columns
        ):
            left_groups = set(splits[left_name][group_column].dropna().tolist())
            right_groups = set(splits[right_name][group_column].dropna().tolist())
            grp_count = len(left_groups.intersection(right_groups))
            if grp_count > 0:
                group_overlaps[pair_key] = grp_count

    return duplicate_overlaps, group_overlaps


def _validate_required_columns(df: pd.DataFrame, config: RunConfig, split_label: str) -> list[str]:
    errors: list[str] = []
    if df.empty:
        errors.append(f"Split '{split_label}' is empty (0 rows).")
        return errors

    ds = config.dataset
    required: list[str] = []
    if config.task_type == "text_generation":
        if ds.messages_column:
            required.append(ds.messages_column)
        else:
            if ds.prompt_column:
                required.append(ds.prompt_column)
            if ds.target_column:
                required.append(ds.target_column)
    elif config.task_type == "multilabel_classification":
        if ds.target_columns:
            required.extend(ds.target_columns)
        elif ds.target_column:
            required.append(ds.target_column)
    elif ds.target_column:
        required.append(ds.target_column)

    if ds.group_column:
        required.append(ds.group_column)
    if ds.time_column:
        required.append(ds.time_column)
    if ds.entity_id_column:
        required.append(ds.entity_id_column)

    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        errors.append(
            f"Split '{split_label}' is missing required column(s): {missing_cols}. "
            f"Found: {list(df.columns)}"
        )

    if (
        config.task_type == "classification"
        and ds.target_column
        and ds.target_column in df.columns
        and split_label in {"all", "train"}
    ):
        n_classes = int(df[ds.target_column].dropna().nunique())
        if n_classes < 2:
            errors.append(
                f"Classification target '{ds.target_column}' in '{split_label}' "
                f"has fewer than 2 classes ({n_classes})."
            )
    return errors


def validate_and_prepare_splits(
    config: RunConfig,
    output_dir: str | Path | None = None,
) -> tuple[dict[str, pd.DataFrame], ValidationReport]:
    """Execute Stage 1: hash, schema check, leakage detection, cleaning, and splitting."""
    ds = config.dataset
    if is_remote_uri(ds.path) and not ds.train_path:
        discovered: dict[str, Path | str] = {"all": ds.path}
        dataset_hash, dvc_tracked = (
            f"uri:{hashlib.sha256(ds.path.encode()).hexdigest()[:16]}",
            False,
        )
    else:
        discovered = discover_splits(
            ds.path,
            train_path=ds.train_path,
            val_path=ds.val_path,
            test_path=ds.test_path,
        )
        dataset_hash, dvc_tracked = compute_dataset_hash([Path(p) for p in discovered.values()])
    errors: list[str] = []
    warnings: list[str] = []
    if not dvc_tracked:
        warnings.append(
            "Dataset is not yet tracked by DVC (.dvc pointer not found); using SHA-256."
        )

    cleaning_summaries: dict[str, Any] = {}
    splits: dict[str, pd.DataFrame] = {}

    if ds.split_strategy == "pre_split" or "all" not in discovered:
        raw_splits = {
            name: load_dataframe(path, max_rows=ds.max_rows, time_column=ds.time_column)
            for name, path in discovered.items()
        }
        if "train" not in raw_splits:
            found_splits = sorted(raw_splits.keys())
            errors.append(f"Pre-split dataset must include a 'train' split; found {found_splits}.")
        for name, frame in raw_splits.items():
            errors.extend(_validate_required_columns(frame, config, name))

        # Check temporal causality across pre-split train -> val -> test when time_column is set
        if not errors and ds.time_column:
            ts_bounds: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
            for name, frame in raw_splits.items():
                parsed = pd.to_datetime(frame[ds.time_column], errors="coerce").dropna()
                if not parsed.empty:
                    ts_bounds[name] = (parsed.min(), parsed.max())
            if (
                "train" in ts_bounds
                and "test" in ts_bounds
                and ts_bounds["train"][1] > ts_bounds["test"][0]
            ):
                errors.append(
                    f"Temporal leakage detected on '{ds.time_column}': train max "
                    f"({ts_bounds['train'][1]}) is after test min ({ts_bounds['test'][0]})."
                )
            if (
                "train" in ts_bounds
                and "val" in ts_bounds
                and ts_bounds["train"][1] > ts_bounds["val"][0]
            ):
                errors.append(
                    f"Temporal leakage detected on '{ds.time_column}': train max "
                    f"({ts_bounds['train'][1]}) is after val min ({ts_bounds['val'][0]})."
                )

        # Check schema alignment across splits
        if len(raw_splits) > 1:
            split_names = sorted(raw_splits.keys())
            base_cols = set(raw_splits[split_names[0]].columns)
            for other_name in split_names[1:]:
                other_cols = set(raw_splits[other_name].columns)
                if base_cols != other_cols:
                    errors.append(
                        f"Schema mismatch between '{split_names[0]}' and '{other_name}': "
                        f"diff={sorted(base_cols.symmetric_difference(other_cols))}"
                    )

        # CRITICAL: Check cross-split leakage BEFORE intra-split cleaning so deliberate
        # train/val duplicates always fail Stage 1 cleanly.
        dup_overlaps, grp_overlaps = (
            check_split_leakage(raw_splits, group_column=ds.group_column)
            if not errors
            else ({}, {})
        )
        for pair, count in dup_overlaps.items():
            errors.append(f"Duplicate sample leakage detected across {pair}: {count} row(s).")
        for pair, count in grp_overlaps.items():
            errors.append(
                f"Group leakage detected on '{ds.group_column}' across {pair}: {count} group(s)."
            )

        if errors:
            raise DataValidationError("; ".join(errors), issues=errors)

        for name, frame in raw_splits.items():
            cleaned, preview = apply_stage1_cleaning(
                frame,
                cleaning=config.cleaning,
                target_column=ds.target_column,
                group_column=ds.group_column,
            )
            splits[name] = cleaned
            cleaning_summaries[name] = preview.model_dump()
    else:
        raw_df = load_dataframe(discovered["all"], max_rows=ds.max_rows, time_column=ds.time_column)
        if ds.joins:
            raw_df, _ = apply_relational_joins(raw_df, ds.joins)
        errors.extend(_validate_required_columns(raw_df, config, "all"))
        if errors:
            raise DataValidationError("; ".join(errors), issues=errors)

        cleaned_df, preview = apply_stage1_cleaning(
            raw_df,
            cleaning=config.cleaning,
            target_column=ds.target_column,
            group_column=ds.group_column,
        )
        if ds.time_column and (
            config.feature_engineering.time_lags or config.feature_engineering.rolling_windows
        ):
            cleaned_df = add_causal_time_features(
                cleaned_df,
                time_column=ds.time_column,
                target_column=ds.target_column,
                entity_id_column=ds.entity_id_column,
                lags=config.feature_engineering.time_lags,
                rolling_windows=config.feature_engineering.rolling_windows,
            )
        cleaning_summaries["all"] = preview.model_dump()
        if isinstance(preview, CleaningPreview) and preview.imputation_deferred_to_train:
            warnings.append(
                f"Imputation ('{config.cleaning.missing_strategy}') deferred to Stage 2 "
                "training preprocessor to prevent split leakage."
            )

        splits = split_dataframe(cleaned_df, config)
        dup_overlaps, grp_overlaps = check_split_leakage(splits, group_column=ds.group_column)
        for pair, count in dup_overlaps.items():
            errors.append(f"Post-split duplicate leakage across {pair}: {count} row(s).")
        for pair, count in grp_overlaps.items():
            errors.append(
                f"Post-split group leakage on '{ds.group_column}' across {pair}: {count} group(s)."
            )
        if errors:
            raise DataValidationError("; ".join(errors), issues=errors)

    processed_paths: dict[str, str] = {}
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        for name, frame in splits.items():
            dest = out_root / f"{name}.parquet"
            try:
                frame.to_parquet(dest, index=False)
            except Exception:
                dest = out_root / f"{name}.jsonl"
                frame.to_json(dest, orient="records", lines=True)
            processed_paths[name] = str(dest)

    sample_frame = next(iter(splits.values()))
    report = ValidationReport(
        passed=True,
        dataset_hash=dataset_hash,
        dvc_tracked=dvc_tracked,
        split_strategy=ds.split_strategy,
        row_counts={name: len(frame) for name, frame in splits.items()},
        schema_columns=list(sample_frame.columns),
        duplicate_overlap_counts=dup_overlaps,
        group_overlap_counts=grp_overlaps,
        cleaning_summary=cleaning_summaries,
        processed_paths=processed_paths,
        errors=[],
        warnings=warnings,
    )

    if output_dir is not None:
        report_path = Path(output_dir) / "validation_report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return splits, report
