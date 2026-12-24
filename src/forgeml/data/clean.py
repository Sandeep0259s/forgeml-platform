"""Reproducible dataset loading, cleaning preview, and splitting transforms (Iteration 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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

from forgeml.config import CleaningConfig, RunConfig

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".parquet", ".jsonl", ".ndjson", ".json"}
REMOTE_SCHEMES = ("http://", "https://", "s3://", "gs://", "hf://")
DUCKDB_LARGE_BYTES = 50 * 1024 * 1024  # 50 MB threshold for out-of-core DuckDB reads
SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation", "dev"),
    "test": ("test", "eval", "evaluation"),
}


class CleaningPreview(BaseModel):
    """Non-mutating before/after summary of a Stage 1 cleaning plan."""

    rows_before: int
    rows_after: int
    rows_dropped_duplicates: int = 0
    rows_dropped_missing: int = 0
    rows_dropped_missing_target: int = 0
    columns_dropped: list[str] = Field(default_factory=list)
    outliers_flagged: int = 0
    imputation_deferred_to_train: bool = False
    outlier_clipping_deferred_to_train: bool = False


def is_remote_uri(path: str | Path) -> bool:
    s = str(path).lower()
    return s.startswith(REMOTE_SCHEMES)


def get_dataset_row_count(path: str | Path) -> int:
    """Fast out-of-core row counter (DuckDB / Parquet metadata / byte-stream scan)."""
    if is_remote_uri(path):
        try:
            import duckdb

            q_path = str(path).replace("'", "''")
            res = duckdb.sql(f"SELECT COUNT(*) FROM '{q_path}'").fetchone()
            return int(res[0]) if res else 0
        except Exception:
            return len(load_dataframe(path))

    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            return int(pq.ParquetFile(file_path).metadata.num_rows)
        except Exception:
            pass
    if suffix in {".csv", ".tsv", ".jsonl", ".ndjson"}:
        with file_path.open("rb") as fh:
            count = sum(buf.count(b"\n") for buf in iter(lambda: fh.read(1024 * 1024), b""))
        return max(0, count - (1 if suffix in {".csv", ".tsv"} else 0))
    return len(load_dataframe(file_path))


def _load_with_duckdb(
    source: str,
    *,
    suffix: str,
    max_rows: int | None = None,
    time_column: str | None = None,
) -> pd.DataFrame | None:
    """Load CSV/TSV/Parquet/JSONL out-of-core via DuckDB when installed."""
    try:
        import duckdb
    except ImportError:
        return None

    escaped = source.replace("'", "''")
    if suffix == ".tsv":
        relation = f"read_csv_auto('{escaped}', delim='\\t', header=true, ignore_errors=false)"
    elif suffix == ".csv":
        relation = f"read_csv_auto('{escaped}', header=true)"
    elif suffix == ".parquet":
        relation = f"read_parquet('{escaped}')"
    elif suffix in {".jsonl", ".ndjson"}:
        relation = f"read_json_auto('{escaped}', format='newline_delimited')"
    else:
        return None

    try:
        con = duckdb.connect(":memory:")
        if max_rows is not None and max_rows > 0:
            if time_column:
                tcol = time_column.replace('"', '""')
                sql = (
                    f'SELECT * FROM (SELECT * FROM {relation} ORDER BY "{tcol}" DESC '
                    f'LIMIT {int(max_rows)}) sub ORDER BY "{tcol}" ASC'
                )
            else:
                sql = f"SELECT * FROM {relation} USING SAMPLE {int(max_rows)} ROWS (reservoir, 42)"
        else:
            sql = f"SELECT * FROM {relation}"
        df = con.execute(sql).fetchdf()
        con.close()
        return df
    except Exception:
        return None


def load_dataframe(
    path: str | Path,
    *,
    max_rows: int | None = None,
    time_column: str | None = None,
) -> pd.DataFrame:
    """Load tabular/JSONL/Parquet data (out-of-core DuckDB for large files/max_rows/remote URIs)."""
    raw_str = str(path)
    if is_remote_uri(raw_str):
        suffix = Path(raw_str.split("?")[0]).suffix.lower() or ".parquet"
        ddb_df = _load_with_duckdb(
            raw_str, suffix=suffix, max_rows=max_rows, time_column=time_column
        )
        if ddb_df is not None:
            return ddb_df
        if suffix == ".parquet":
            df = pd.read_parquet(raw_str)
        elif suffix == ".tsv":
            df = pd.read_csv(raw_str, sep="\t", nrows=max_rows)
        else:
            df = pd.read_csv(raw_str, nrows=max_rows)
        return df.iloc[:max_rows].reset_index(drop=True) if max_rows else df

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Expected a file path, got directory: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported dataset format '{suffix}' for {file_path}. "
            f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Use DuckDB out-of-core engine automatically for multi-GB files, max_rows sampling, or Parquet
    use_duckdb = (
        max_rows is not None
        or file_path.stat().st_size >= DUCKDB_LARGE_BYTES
        or suffix == ".parquet"
    )
    if use_duckdb and suffix in {".csv", ".tsv", ".parquet"}:
        ddb_df = _load_with_duckdb(
            str(file_path), suffix=suffix, max_rows=max_rows, time_column=time_column
        )
        if ddb_df is not None:
            return ddb_df

    try:
        if suffix == ".csv":
            df = pd.read_csv(file_path, nrows=max_rows if not time_column else None)
            if max_rows and len(df) > max_rows:
                df = (
                    df.sort_values(time_column).tail(max_rows).reset_index(drop=True)
                    if time_column and time_column in df.columns
                    else df.sample(n=max_rows, random_state=42).reset_index(drop=True)
                )
            return df
        if suffix == ".tsv":
            df = pd.read_csv(file_path, sep="\t", nrows=max_rows if not time_column else None)
            if max_rows and len(df) > max_rows:
                df = (
                    df.sort_values(time_column).tail(max_rows).reset_index(drop=True)
                    if time_column and time_column in df.columns
                    else df.sample(n=max_rows, random_state=42).reset_index(drop=True)
                )
            return df
        if suffix == ".parquet":
            df = pd.read_parquet(file_path)
            if max_rows and len(df) > max_rows:
                df = (
                    df.sort_values(time_column).tail(max_rows).reset_index(drop=True)
                    if time_column and time_column in df.columns
                    else df.sample(n=max_rows, random_state=42).reset_index(drop=True)
                )
            return df
        if suffix in {".jsonl", ".ndjson"}:
            records: list[dict[str, Any]] = []
            with file_path.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Corrupt JSON on line {line_no} of {file_path}: {exc}"
                        ) from exc
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            f"Expected JSON object on line {line_no} of {file_path}, "
                            f"got {type(parsed).__name__}."
                        )
                    records.append(parsed)
                    if max_rows is not None and len(records) >= max_rows:
                        break
            return pd.DataFrame(records)
        # .json
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            df = pd.DataFrame(data)
            return df.iloc[:max_rows].reset_index(drop=True) if max_rows else df
        if isinstance(data, dict):
            return pd.DataFrame([data])
        raise ValueError(f"Unsupported JSON root type {type(data).__name__} in {file_path}.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse dataset file {file_path}: {exc}") from exc


def discover_splits(
    dataset_path: str | Path,
    train_path: str | None = None,
    val_path: str | None = None,
    test_path: str | None = None,
) -> dict[str, Path]:
    """Detect explicit or directory-based train/val/test split files, or a single unsplit file."""
    if train_path:
        splits: dict[str, Path] = {"train": Path(train_path)}
        if val_path:
            splits["val"] = Path(val_path)
        if test_path:
            splits["test"] = Path(test_path)
        return splits

    root = Path(dataset_path)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path not found: {root}")

    if root.is_file():
        return {"all": root}

    found: dict[str, Path] = {}
    candidates = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for split_name, aliases in SPLIT_ALIASES.items():
        for file_path in candidates:
            stem = file_path.stem.lower()
            if stem in aliases:
                found[split_name] = file_path
                break

    if found:
        return found

    if len(candidates) == 1:
        return {"all": candidates[0]}

    raise FileNotFoundError(
        f"No recognized split files (train/val/test) or single dataset file found in {root}."
    )


def _count_iqr_outliers(df: pd.DataFrame, exclude_cols: set[str]) -> int:
    numeric_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns if col not in exclude_cols
    ]
    if not numeric_cols or df.empty:
        return 0

    outlier_mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask |= (df[col] < lower) | (df[col] > upper)
    return int(outlier_mask.sum())


def _canonical_row_series(df: pd.DataFrame) -> pd.Series:
    """Serialize rows canonically so unhashable cells (lists/dicts in JSONL) can be deduplicated."""
    return df.apply(
        lambda row: json.dumps(
            {col: _normalize_scalar(row[col]) for col in df.columns},
            sort_keys=True,
            default=str,
        ),
        axis=1,
    )


def _normalize_scalar(val: Any) -> Any:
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


def count_exact_duplicates(df: pd.DataFrame) -> int:
    """Count exact duplicate rows safely even when cells contain lists or dicts."""
    if df.empty:
        return 0
    try:
        return int(df.duplicated().sum())
    except TypeError:
        return int(_canonical_row_series(df).duplicated().sum())


def apply_stage1_cleaning(
    df: pd.DataFrame,
    cleaning: CleaningConfig,
    target_column: str | None = None,
    group_column: str | None = None,
) -> tuple[pd.DataFrame, CleaningPreview]:
    """Apply leak-free Stage 1 cleaning transforms and return cleaned DataFrame + summary."""
    rows_before = len(df)
    cleaned = df.copy()

    protected = {c for c in (target_column, group_column) if c}
    drop_cols = [c for c in cleaning.drop_columns if c in cleaned.columns]
    forbidden_drops = protected.intersection(drop_cols)
    if forbidden_drops:
        raise ValueError(f"Cannot drop required target/group column(s): {sorted(forbidden_drops)}")

    if drop_cols:
        cleaned = cleaned.drop(columns=drop_cols)

    outliers_flagged = _count_iqr_outliers(cleaned, exclude_cols=protected)

    rows_dropped_target = 0
    if target_column and target_column in cleaned.columns:
        before_target = len(cleaned)
        cleaned = cleaned.dropna(subset=[target_column])
        rows_dropped_target = before_target - len(cleaned)

    rows_dropped_dups = 0
    if cleaning.drop_duplicates and not cleaned.empty:
        before_dups = len(cleaned)
        try:
            cleaned = cleaned.drop_duplicates()
        except TypeError:
            dup_mask = _canonical_row_series(cleaned).duplicated()
            cleaned = cleaned.loc[~dup_mask]
        rows_dropped_dups = before_dups - len(cleaned)

    rows_dropped_missing = 0
    imputation_deferred = False
    if cleaning.missing_strategy == "drop":
        before_missing = len(cleaned)
        cleaned = cleaned.dropna()
        rows_dropped_missing = before_missing - len(cleaned)
    elif cleaning.missing_strategy in {"median", "mean", "most_frequent"}:
        # Imputation statistics MUST be fit strictly on the training split in Stage 2.
        imputation_deferred = True

    cleaned = cleaned.reset_index(drop=True)
    preview = CleaningPreview(
        rows_before=rows_before,
        rows_after=len(cleaned),
        rows_dropped_duplicates=rows_dropped_dups,
        rows_dropped_missing=rows_dropped_missing,
        rows_dropped_missing_target=rows_dropped_target,
        columns_dropped=drop_cols,
        outliers_flagged=outliers_flagged,
        imputation_deferred_to_train=imputation_deferred,
        outlier_clipping_deferred_to_train=cleaning.clip_outliers_iqr,
    )
    return cleaned, preview


def preview_cleaning(
    df: pd.DataFrame,
    cleaning: CleaningConfig,
    target_column: str | None = None,
    group_column: str | None = None,
) -> CleaningPreview:
    """Preview before/after row counts without mutating the input DataFrame."""
    _, preview = apply_stage1_cleaning(
        df,
        cleaning=cleaning,
        target_column=target_column,
        group_column=group_column,
    )
    return preview


def add_causal_time_features(
    df: pd.DataFrame,
    *,
    time_column: str,
    target_column: str | None = None,
    entity_id_column: str | None = None,
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
) -> pd.DataFrame:
    """Compute strictly causal (past-only) lag and rolling features sorted by time_column."""
    lags = [int(k) for k in (lags or []) if int(k) >= 1]
    windows = [int(w) for w in (rolling_windows or []) if int(w) >= 2]
    if not lags and not windows:
        return df

    out = df.copy()
    parsed_time = pd.to_datetime(out[time_column], errors="coerce")
    out["_forgeml_sort_ts"] = parsed_time
    sort_cols = (
        [entity_id_column, "_forgeml_sort_ts"]
        if entity_id_column and entity_id_column in out.columns
        else ["_forgeml_sort_ts"]
    )
    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # Candidate series for causal lags: numeric target (forecasting) or top numeric covariates
    lag_cols: list[str] = []
    if (
        target_column
        and target_column in out.columns
        and pd.api.types.is_numeric_dtype(out[target_column])
    ):
        lag_cols.append(target_column)
    if not lag_cols:
        for col in out.columns:
            if col in {time_column, entity_id_column, target_column, "_forgeml_sort_ts"}:
                continue
            if pd.api.types.is_numeric_dtype(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
                lag_cols.append(str(col))
            if len(lag_cols) >= 3:
                break

    use_group = bool(entity_id_column and entity_id_column in out.columns)
    for col in lag_cols:
        series = out[col].astype(float)
        if use_group:
            grouped = out.groupby(entity_id_column, sort=False)[col]
            for lag in lags:
                out[f"{col}_lag_{lag}"] = grouped.shift(lag)
            shifted = grouped.shift(1)
            for w in windows:
                out[f"{col}_roll_mean_{w}"] = shifted.groupby(
                    out[entity_id_column], sort=False
                ).transform(lambda s, win=w: s.rolling(win, min_periods=1).mean())
                out[f"{col}_roll_std_{w}"] = shifted.groupby(
                    out[entity_id_column], sort=False
                ).transform(lambda s, win=w: s.rolling(win, min_periods=2).std())
        else:
            for lag in lags:
                out[f"{col}_lag_{lag}"] = series.shift(lag)
            shifted = series.shift(1)
            for w in windows:
                out[f"{col}_roll_mean_{w}"] = shifted.rolling(w, min_periods=1).mean()
                out[f"{col}_roll_std_{w}"] = shifted.rolling(w, min_periods=2).std()

    return out.drop(columns=["_forgeml_sort_ts"])


def split_dataframe(df: pd.DataFrame, config: RunConfig) -> dict[str, pd.DataFrame]:
    """Split a cleaned single DataFrame according to config.dataset.split_strategy."""
    ds = config.dataset
    seed = config.seed
    target = ds.target_column
    group_col = ds.group_column

    if len(df) < 3:
        raise ValueError(f"Dataset too small to split ({len(df)} rows); need at least 3 rows.")

    if ds.split_strategy == "train_val_test":
        if group_col:
            return _group_train_val_test_split(df, group_col, ds.test_size, ds.val_size, seed)
        stratify = _safe_stratify(df, target, config.task_type, min_count=3)
        train_val_df, test_df = train_test_split(
            df,
            test_size=ds.test_size,
            random_state=seed,
            stratify=stratify,
        )
        if ds.val_size == 0.0:
            return {
                "train": train_val_df.reset_index(drop=True),
                "test": test_df.reset_index(drop=True),
            }
        relative_val = ds.val_size / (1.0 - ds.test_size)
        val_stratify = _safe_stratify(train_val_df, target, config.task_type, min_count=2)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=relative_val,
            random_state=seed,
            stratify=val_stratify,
        )
        return {
            "train": train_df.reset_index(drop=True),
            "val": val_df.reset_index(drop=True),
            "test": test_df.reset_index(drop=True),
        }

    if ds.split_strategy == "stratified_kfold":
        stratify = _safe_stratify(df, target, config.task_type, min_count=2)
        train_df, test_df = train_test_split(
            df,
            test_size=ds.test_size,
            random_state=seed,
            stratify=stratify,
        )
        train_df = train_df.reset_index(drop=True)
        n_splits = min(ds.n_splits, len(train_df))
        use_stratified = False
        if target and config.task_type == "classification":
            min_class = int(train_df[target].value_counts().min())
            n_splits = min(n_splits, min_class)
            use_stratified = True
        if n_splits < 2:
            raise ValueError("Not enough samples in training split to perform K-Fold CV.")

        folds = np.zeros(len(train_df), dtype=int)
        if use_stratified and target:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for fold_idx, (_, val_idx) in enumerate(skf.split(train_df, train_df[target])):
                folds[val_idx] = fold_idx
        else:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for fold_idx, (_, val_idx) in enumerate(kf.split(train_df)):
                folds[val_idx] = fold_idx
        train_df["cv_fold"] = folds
        return {
            "train": train_df,
            "test": test_df.reset_index(drop=True),
        }

    if ds.split_strategy == "group_kfold":
        if not group_col:
            raise ValueError("group_column is required for group_kfold.")
        n_groups = int(df[group_col].nunique(dropna=True))
        if n_groups < 3:
            raise ValueError(
                f"group_kfold requires at least 3 unique groups in '{group_col}', found {n_groups}."
            )
        gss = GroupShuffleSplit(n_splits=1, test_size=ds.test_size, random_state=seed)
        train_idx, test_idx = next(gss.split(df, groups=df[group_col]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        train_groups = int(train_df[group_col].nunique(dropna=True))
        n_splits = min(ds.n_splits, train_groups)
        if n_splits < 2:
            raise ValueError(
                f"Not enough unique groups in training split ({train_groups}) for GroupKFold."
            )
        gkf = GroupKFold(n_splits=n_splits)
        folds = np.zeros(len(train_df), dtype=int)
        for fold_idx, (_, val_idx) in enumerate(gkf.split(train_df, groups=train_df[group_col])):
            folds[val_idx] = fold_idx
        train_df["cv_fold"] = folds
        return {
            "train": train_df,
            "test": test_df,
        }

    if ds.split_strategy == "time_series_split":
        time_col = ds.time_column
        if not time_col or time_col not in df.columns:
            raise ValueError(f"time_column '{time_col}' is required for time_series_split.")
        ordered = df.copy()
        ordered["_forgeml_ts"] = pd.to_datetime(ordered[time_col], errors="coerce")
        if ordered["_forgeml_ts"].isna().all():
            ordered["_forgeml_ts"] = ordered[time_col]
        ordered = (
            ordered.sort_values("_forgeml_ts", kind="mergesort")
            .drop(columns=["_forgeml_ts"])
            .reset_index(drop=True)
        )

        n_total = len(ordered)
        n_test = max(1, int(round(n_total * ds.test_size)))
        if n_total - n_test < 4:
            raise ValueError("Not enough training rows before the chronological test holdout.")
        train_df = ordered.iloc[: n_total - n_test].reset_index(drop=True)
        test_df = ordered.iloc[n_total - n_test :].reset_index(drop=True)

        n_splits = min(ds.n_splits, max(2, len(train_df) // 3 - 1))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        folds = np.full(len(train_df), -1, dtype=int)
        for fold_idx, (_, val_idx) in enumerate(tscv.split(train_df)):
            folds[val_idx] = fold_idx
        train_df["cv_fold"] = folds
        return {
            "train": train_df,
            "test": test_df,
        }

    raise ValueError(f"split_dataframe does not support strategy '{ds.split_strategy}'.")


def _safe_stratify(
    df: pd.DataFrame,
    target_column: str | None,
    task_type: str,
    min_count: int,
) -> pd.Series | None:
    if task_type != "classification" or not target_column or target_column not in df.columns:
        return None
    counts = df[target_column].value_counts()
    if len(counts) < 2 or int(counts.min()) < min_count:
        return None
    return df[target_column]


def _group_train_val_test_split(
    df: pd.DataFrame,
    group_column: str,
    test_size: float,
    val_size: float,
    seed: int,
) -> dict[str, pd.DataFrame]:
    n_groups = int(df[group_column].nunique(dropna=True))
    min_groups = 3 if val_size > 0 else 2
    if n_groups < min_groups:
        raise ValueError(
            f"Need at least {min_groups} unique groups in '{group_column}', found {n_groups}."
        )

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df[group_column]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    if val_size == 0.0:
        return {"train": train_val_df, "test": test_df}

    relative_val = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df[group_column]))
    return {
        "train": train_val_df.iloc[train_idx].reset_index(drop=True),
        "val": train_val_df.iloc[val_idx].reset_index(drop=True),
        "test": test_df,
    }
