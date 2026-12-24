"""Zero-leakage feature audit, engineering, and selection transformers (fit strictly on train)."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from forgeml.config import (
    CleaningConfig,
    FeatureEngineeringConfig,
    FeatureSelectionConfig,
    ScalingStrategy,
)

SCALE_SENSITIVE_ADAPTERS = {"linear", "svm", "knn", "mlp", "naive_bayes"}


class FeatureAuditReport(BaseModel):
    """Automated feature quality & redundancy audit computed by the profiler."""

    constant_columns: list[str] = Field(default_factory=list)
    high_missing_columns: dict[str, float] = Field(default_factory=dict)
    id_like_columns: list[str] = Field(default_factory=list)
    high_correlation_pairs: list[dict[str, Any]] = Field(default_factory=list)
    skewed_columns: dict[str, float] = Field(default_factory=dict)
    text_columns: list[str] = Field(default_factory=list)
    datetime_columns: list[str] = Field(default_factory=list)


_ST_MODEL_CACHE: dict[str, Any] = {}


def _is_datetime_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        sample = series.dropna().astype(str).iloc[:30]
        if sample.empty:
            return False
        if sample.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean() >= 0.8:
            parsed = pd.to_datetime(sample, errors="coerce")
            return bool(parsed.notna().mean() >= 0.8)
    return False


def detect_free_text_columns(df: pd.DataFrame, candidate_cols: list[str]) -> list[str]:
    """Detect free-text / natural-language columns (multi-word or long high-cardinality strings)."""
    text_cols: list[str] = []
    for col in candidate_cols:
        if col not in df.columns:
            continue
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        if _is_datetime_series(series):
            continue
        non_null = series.dropna().astype(str)
        if non_null.empty:
            continue
        sample = non_null.iloc[:500]
        avg_words = float(sample.str.split().str.len().mean())
        avg_chars = float(sample.str.len().mean())
        n_uniq = int(sample.nunique())
        uniq_ratio = n_uniq / max(len(sample), 1)
        if (avg_words >= 2.3 and n_uniq >= 10) or (avg_chars >= 28.0 and uniq_ratio >= 0.05):
            text_cols.append(str(col))
    return text_cols


def audit_features(
    df: pd.DataFrame,
    exclude_columns: set[str] | None = None,
    *,
    missing_threshold: float = 0.40,
    corr_threshold: float = 0.95,
    skew_threshold: float = 2.0,
) -> FeatureAuditReport:
    """Inspect candidate feature columns for redundancy, leakage clues, skew, and missingness."""
    excluded = exclude_columns or set()
    feature_cols = [c for c in df.columns if c not in excluded]
    if df.empty or not feature_cols:
        return FeatureAuditReport()

    n_rows = len(df)
    constant_cols: list[str] = []
    high_missing: dict[str, float] = {}
    id_like: list[str] = []
    skewed: dict[str, float] = {}

    numeric_cols: list[str] = []
    for col in feature_cols:
        series = df[col]
        miss_ratio = float(series.isna().mean())
        if miss_ratio > missing_threshold:
            high_missing[str(col)] = round(miss_ratio, 4)

        try:
            n_unique = int(series.nunique(dropna=True))
        except TypeError:
            n_unique = int(series.dropna().astype(str).nunique())

        if n_unique <= 1:
            constant_cols.append(str(col))
            continue

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(str(col))
            non_null = series.dropna()
            if len(non_null) >= 10:
                with contextlib.suppress(Exception):
                    sk = float(non_null.skew())
                    if np.isfinite(sk) and abs(sk) >= skew_threshold:
                        skewed[str(col)] = round(sk, 3)
            if (
                pd.api.types.is_integer_dtype(series)
                and n_rows >= 30
                and (n_unique / n_rows) > 0.98
                and "id" in str(col).lower()
            ):
                id_like.append(str(col))
        elif n_rows >= 30 and (n_unique / n_rows) > 0.95 and n_unique > 25:
            id_like.append(str(col))

    corr_pairs: list[dict[str, Any]] = []
    if len(numeric_cols) >= 2:
        sample_cols = numeric_cols[:60]
        corr_df = df[sample_cols].corr(numeric_only=True).abs()
        for i in range(len(sample_cols)):
            for j in range(i + 1, len(sample_cols)):
                val = corr_df.iloc[i, j]
                if pd.notna(val) and float(val) >= corr_threshold:
                    corr_pairs.append(
                        {
                            "col_a": sample_cols[i],
                            "col_b": sample_cols[j],
                            "corr": round(float(val), 4),
                        }
                    )
        corr_pairs.sort(key=lambda x: -x["corr"])

    dt_cols = [c for c in feature_cols if _is_datetime_series(df[c])]
    txt_cols = detect_free_text_columns(df, [c for c in feature_cols if c not in set(dt_cols)])

    return FeatureAuditReport(
        constant_columns=constant_cols,
        high_missing_columns=high_missing,
        id_like_columns=id_like,
        high_correlation_pairs=corr_pairs[:25],
        skewed_columns=skewed,
        text_columns=txt_cols,
        datetime_columns=dt_cols,
    )


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to train-split IQR bounds (fit strictly on train)."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> IQRClipper:
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"f_{i}" for i in range(len(self.lower_))], dtype=object)


class SafeLog1pTransformer(BaseEstimator, TransformerMixin):
    """Sign-preserving log1p transform (`sign(x) * log1p(|x|)`) safe for negative/zero values."""

    def fit(self, X: Any, y: Any = None) -> SafeLog1pTransformer:
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.sign(arr) * np.log1p(np.abs(arr))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"f_{i}" for i in range(self.n_features_in_)], dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical columns by their training-split normalized frequency."""

    def __init__(self, min_frequency: float = 0.0) -> None:
        self.min_frequency = min_frequency

    def fit(self, X: Any, y: Any = None) -> FrequencyEncoder:
        df = pd.DataFrame(X)
        self.freq_maps_: list[dict[str, float]] = []
        for idx in range(df.shape[1]):
            vc = df.iloc[:, idx].astype(str).value_counts(normalize=True)
            fmap = {
                str(k): float(v) for k, v in vc.items() if float(v) >= float(self.min_frequency)
            }
            self.freq_maps_.append(fmap)
        self.n_features_in_ = df.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        out = np.zeros((len(df), len(self.freq_maps_)), dtype=float)
        for idx, fmap in enumerate(self.freq_maps_):
            out[:, idx] = (
                df.iloc[:, idx].astype(str).map(lambda v, m=fmap: m.get(v, 0.0)).to_numpy()
            )
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray([f"{c}_freq" for c in input_features], dtype=object)
        return np.asarray([f"cat_{i}_freq" for i in range(len(self.freq_maps_))], dtype=object)


class DatetimeExpander(BaseEstimator, TransformerMixin):
    """Expand datetime columns into calendar and cyclical sin/cos numeric features."""

    def __init__(self, enabled: bool = True, cyclical: bool = True) -> None:
        self.enabled = enabled
        self.cyclical = cyclical

    def fit(self, X: pd.DataFrame, y: Any = None) -> DatetimeExpander:
        self.datetime_cols_: list[str] = []
        self.has_hour_: dict[str, bool] = {}
        if not self.enabled or not isinstance(X, pd.DataFrame):
            return self
        for col in X.columns:
            series = X[col]
            if _is_datetime_series(series):
                self.datetime_cols_.append(str(col))
                dt = pd.to_datetime(series.dropna().iloc[:200], errors="coerce")
                self.has_hour_[str(col)] = bool(
                    not dt.empty and (dt.dt.hour.nunique() > 1 or (dt.dt.hour != 0).any())
                )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.datetime_cols_:
            return X
        out = X.copy()
        for col in self.datetime_cols_:
            if col not in out.columns:
                continue
            dt = pd.to_datetime(out[col], errors="coerce")
            out[f"{col}_year"] = dt.dt.year.astype(float)
            out[f"{col}_month"] = dt.dt.month.astype(float)
            out[f"{col}_day"] = dt.dt.day.astype(float)
            out[f"{col}_dayofweek"] = dt.dt.day_of_week.astype(float)
            if self.cyclical:
                month_rad = 2.0 * np.pi * dt.dt.month.fillna(1).astype(float) / 12.0
                dow_rad = 2.0 * np.pi * dt.dt.day_of_week.fillna(0).astype(float) / 7.0
                out[f"{col}_month_sin"] = np.sin(month_rad)
                out[f"{col}_month_cos"] = np.cos(month_rad)
                out[f"{col}_dow_sin"] = np.sin(dow_rad)
                out[f"{col}_dow_cos"] = np.cos(dow_rad)
            if self.has_hour_.get(col, False):
                hour = dt.dt.hour.fillna(0).astype(float)
                out[f"{col}_hour"] = hour
                if self.cyclical:
                    hour_rad = 2.0 * np.pi * hour / 24.0
                    out[f"{col}_hour_sin"] = np.sin(hour_rad)
                    out[f"{col}_hour_cos"] = np.cos(hour_rad)
            out = out.drop(columns=[col])
        return out


class TextColumnFeaturizer(BaseEstimator, TransformerMixin):
    """Train-only free-text / multilingual featurizer (TF-IDF word/char + SVD or embeddings)."""

    def __init__(
        self,
        *,
        strategy: str = "tfidf_char",
        n_components: int = 24,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        seed: int = 42,
    ) -> None:
        self.strategy = strategy
        self.n_components = n_components
        self.embedding_model = embedding_model
        self.seed = seed

    def _get_st_model(self) -> Any:
        if self.embedding_model not in _ST_MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            _ST_MODEL_CACHE[self.embedding_model] = SentenceTransformer(self.embedding_model)
        return _ST_MODEL_CACHE[self.embedding_model]

    def _encode_column_texts(self, texts: list[str], col_state: dict[str, Any]) -> np.ndarray:
        mode = col_state["mode"]
        if mode == "embeddings":
            model = self._get_st_model()
            emb = np.asarray(
                model.encode(
                    texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True
                ),
                dtype=np.float32,
            )
            svd = col_state.get("svd")
            dense = svd.transform(emb) if svd is not None else emb
        else:
            mats = [col_state["word_vec"].transform(texts)]
            if "char_vec" in col_state:
                mats.append(col_state["char_vec"].transform(texts))
            X_sp = sparse.hstack(mats, format="csr") if len(mats) > 1 else mats[0]
            svd = col_state.get("svd")
            dense = svd.transform(X_sp) if svd is not None else X_sp.toarray()

        char_len = np.array([len(t) for t in texts], dtype=float).reshape(-1, 1)
        word_cnt = np.array([len(t.split()) for t in texts], dtype=float).reshape(-1, 1)
        return np.hstack([np.asarray(dense, dtype=float), char_len, word_cnt])

    def fit(self, X: Any, y: Any = None) -> TextColumnFeaturizer:
        df = pd.DataFrame(X)
        self.col_names_ = [str(c) for c in df.columns]
        self.col_states_: list[dict[str, Any]] = []
        self.out_names_: list[str] = []

        for col_idx, col_name in enumerate(self.col_names_):
            texts = df.iloc[:, col_idx].fillna("").astype(str).tolist()
            mode = self.strategy
            if mode == "embeddings":
                try:
                    model = self._get_st_model()
                    emb = np.asarray(
                        model.encode(
                            texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True
                        ),
                        dtype=np.float32,
                    )
                    svd: TruncatedSVD | None = None
                    out_dim = emb.shape[1]
                    if emb.shape[1] > self.n_components and len(texts) > self.n_components + 2:
                        svd = TruncatedSVD(n_components=self.n_components, random_state=self.seed)
                        svd.fit(emb)
                        out_dim = self.n_components
                    self.col_states_.append({"mode": "embeddings", "svd": svd, "dim": out_dim})
                    self.out_names_.extend([f"{col_name}_emb_{i}" for i in range(out_dim)])
                    self.out_names_.extend([f"{col_name}_char_len", f"{col_name}_word_cnt"])
                    continue
                except Exception:
                    mode = "tfidf_char"

            word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=4000,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
            )
            try:
                Xw = word_vec.fit_transform(texts)
            except ValueError:
                word_vec = TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 4), max_features=2000
                )
                Xw = word_vec.fit_transform([t or "_" for t in texts])

            state: dict[str, Any] = {"mode": mode, "word_vec": word_vec}
            X_sp = Xw
            if mode == "tfidf_char":
                char_vec = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=4000,
                    sublinear_tf=True,
                )
                with contextlib.suppress(ValueError):
                    Xc = char_vec.fit_transform(texts)
                    state["char_vec"] = char_vec
                    X_sp = sparse.hstack([Xw, Xc], format="csr")

            max_k = min(self.n_components, X_sp.shape[1] - 1, max(1, len(texts) - 1))
            if max_k >= 2 and X_sp.shape[1] > max_k:
                svd_t = TruncatedSVD(n_components=max_k, random_state=self.seed)
                svd_t.fit(X_sp)
                state["svd"] = svd_t
                out_dim = max_k
            else:
                state["svd"] = None
                out_dim = int(X_sp.shape[1])

            state["dim"] = out_dim
            self.col_states_.append(state)
            self.out_names_.extend([f"{col_name}_txt_{i}" for i in range(out_dim)])
            self.out_names_.extend([f"{col_name}_char_len", f"{col_name}_word_cnt"])

        return self

    def transform(self, X: Any) -> np.ndarray:
        df = pd.DataFrame(X)
        blocks = [
            self._encode_column_texts(
                df.iloc[:, idx].fillna("").astype(str).tolist(),
                state,
            )
            for idx, state in enumerate(self.col_states_)
        ]
        return np.hstack(blocks) if blocks else np.zeros((len(df), 0), dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.out_names_, dtype=object)


class TrainOnlyColumnFilter(BaseEstimator, TransformerMixin):
    """Filter redundant, constant, high-missing, or excluded columns strictly on X_train."""

    def __init__(
        self,
        *,
        drop_constant: bool = True,
        max_missing_ratio: float = 0.6,
        max_correlation: float | None = None,
        include_features: tuple[str, ...] = (),
        exclude_features: tuple[str, ...] = (),
    ) -> None:
        self.drop_constant = drop_constant
        self.max_missing_ratio = max_missing_ratio
        self.max_correlation = max_correlation
        self.include_features = include_features
        self.exclude_features = exclude_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> TrainOnlyColumnFilter:
        df = pd.DataFrame(X)
        dropped: dict[str, str] = {}
        candidates = list(df.columns)

        if self.include_features:
            include_set = set(self.include_features)
            for col in list(candidates):
                if col not in include_set:
                    dropped[str(col)] = "not_in_include_features"
                    candidates.remove(col)

        if self.exclude_features:
            exclude_set = set(self.exclude_features)
            for col in list(candidates):
                if col in exclude_set:
                    dropped[str(col)] = "excluded_by_user"
                    candidates.remove(col)

        for col in list(candidates):
            series = df[col]
            miss_ratio = float(series.isna().mean())
            if miss_ratio > self.max_missing_ratio:
                dropped[str(col)] = (
                    f"high_missing ({miss_ratio:.0%} > {self.max_missing_ratio:.0%})"
                )
                candidates.remove(col)
                continue
            if self.drop_constant:
                try:
                    n_uniq = int(series.nunique(dropna=True))
                except TypeError:
                    n_uniq = int(series.dropna().astype(str).nunique())
                if n_uniq <= 1:
                    dropped[str(col)] = "constant_column"
                    candidates.remove(col)

        if self.max_correlation is not None:
            num_cols = [
                c
                for c in candidates
                if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            ]
            if len(num_cols) >= 2:
                corr = df[num_cols].corr(numeric_only=True).abs()
                to_drop: set[str] = set()
                for i in range(len(num_cols)):
                    if num_cols[i] in to_drop:
                        continue
                    for j in range(i + 1, len(num_cols)):
                        col_j = num_cols[j]
                        if col_j in to_drop:
                            continue
                        val = corr.iloc[i, j]
                        if pd.notna(val) and float(val) >= self.max_correlation:
                            to_drop.add(col_j)
                            dropped[str(col_j)] = (
                                f"high_correlation_with_{num_cols[i]} ({float(val):.2f})"
                            )
                candidates = [c for c in candidates if c not in to_drop]

        # Safety net: never drop all columns
        if not candidates and len(df.columns) > 0:
            first_col = df.columns[0]
            candidates = [first_col]
            dropped.pop(str(first_col), None)

        self.kept_columns_: list[str] = [str(c) for c in candidates]
        self.dropped_reasons_: dict[str, str] = dropped
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)
        return df[self.kept_columns_]


class TrainOnlyFeatureSelector(BaseEstimator, TransformerMixin):
    """Post-encoding feature selection (mutual_info, L1, model_importance) fit strictly on train."""

    def __init__(
        self,
        *,
        method: str = "none",
        top_k: int | None = None,
        cumulative_importance: float | None = None,
        task_type: str = "classification",
        seed: int = 42,
    ) -> None:
        self.method = method
        self.top_k = top_k
        self.cumulative_importance = cumulative_importance
        self.task_type = task_type
        self.seed = seed

    def fit(self, X: Any, y: Any = None) -> TrainOnlyFeatureSelector:
        arr = np.asarray(X, dtype=float)
        n_features = arr.shape[1]
        self.n_features_in_ = n_features

        if self.method == "none" or y is None or n_features <= 1:
            self.selected_indices_ = np.arange(n_features, dtype=int)
            self.scores_ = np.ones(n_features, dtype=float)
            return self

        # Replace any remaining NaNs transiently for selector scoring
        clean_X = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        y_arr = np.asarray(y)
        is_multilabel = y_arr.ndim == 2 and y_arr.shape[1] > 1

        if self.method == "mutual_info":
            if self.task_type == "regression":
                scores = mutual_info_regression(clean_X, y_arr, random_state=self.seed)
            elif is_multilabel:
                per_label = [
                    mutual_info_classif(clean_X, y_arr[:, j], random_state=self.seed)
                    for j in range(y_arr.shape[1])
                ]
                scores = np.mean(per_label, axis=0)
            else:
                scores = mutual_info_classif(clean_X, y_arr, random_state=self.seed)
        elif self.method == "l1":
            if self.task_type == "regression":
                model = Lasso(alpha=0.01, random_state=self.seed, max_iter=2000)
                model.fit(clean_X, y_arr)
                scores = np.abs(model.coef_)
            elif is_multilabel:
                per_label = []
                for j in range(y_arr.shape[1]):
                    if len(np.unique(y_arr[:, j])) < 2:
                        per_label.append(np.zeros(n_features))
                        continue
                    lr = LogisticRegression(
                        l1_ratio=1.0,
                        solver="saga",
                        C=0.5,
                        max_iter=500,
                        random_state=self.seed,
                    )
                    lr.fit(clean_X, y_arr[:, j])
                    per_label.append(np.abs(lr.coef_).mean(axis=0))
                scores = np.mean(per_label, axis=0)
            else:
                lr = LogisticRegression(
                    l1_ratio=1.0,
                    solver="saga",
                    C=0.5,
                    max_iter=500,
                    random_state=self.seed,
                )
                lr.fit(clean_X, y_arr)
                coef = np.abs(lr.coef_)
                scores = coef.mean(axis=0) if coef.ndim > 1 else coef
        else:  # model_importance
            if self.task_type == "regression":
                et = ExtraTreesRegressor(n_estimators=50, random_state=self.seed, n_jobs=-1)
            else:
                et = ExtraTreesClassifier(n_estimators=50, random_state=self.seed, n_jobs=-1)
            et.fit(clean_X, y_arr)
            scores = np.asarray(et.feature_importances_, dtype=float)

        scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)
        self.scores_ = scores
        order = np.argsort(-scores)

        if self.top_k is not None:
            k = max(1, min(int(self.top_k), n_features))
            selected = order[:k]
        elif self.cumulative_importance is not None and scores.sum() > 0:
            cum = np.cumsum(scores[order]) / scores.sum()
            cutoff = int(np.searchsorted(cum, self.cumulative_importance)) + 1
            selected = order[: max(1, min(cutoff, n_features))]
        else:
            # Default: keep features with strictly positive score (or top 80% if all positive)
            pos = order[scores[order] > 0]
            if len(pos) == 0:
                selected = order[: max(1, n_features)]
            elif len(pos) == n_features and n_features > 5:
                selected = order[: max(1, int(np.ceil(0.8 * n_features)))]
            else:
                selected = pos

        self.selected_indices_ = np.sort(selected)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X)
        return arr[:, self.selected_indices_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            names = np.asarray(input_features, dtype=object)
            if len(self.selected_indices_) == 0 or int(np.max(self.selected_indices_)) < len(names):
                return names[self.selected_indices_]
        return np.asarray([f"f_{i}" for i in self.selected_indices_], dtype=object)


class AdaptiveColumnPreprocessor(BaseEstimator, TransformerMixin):
    """Wraps DatetimeExpander + TrainOnlyColumnFilter + ColumnTransformer as one sklearn step."""

    def __init__(
        self,
        *,
        cleaning: CleaningConfig,
        feature_engineering: FeatureEngineeringConfig,
        feature_selection: FeatureSelectionConfig,
        adapter_name: str,
    ) -> None:
        self.cleaning = cleaning
        self.feature_engineering = feature_engineering
        self.feature_selection = feature_selection
        self.adapter_name = adapter_name

    def _resolve_scaling(self) -> ScalingStrategy:
        if self.feature_engineering.scaling != "auto":
            return self.feature_engineering.scaling
        return "standard" if self.adapter_name in SCALE_SENSITIVE_ADAPTERS else "none"

    def fit(self, X: pd.DataFrame, y: Any = None) -> AdaptiveColumnPreprocessor:
        self.dt_expander_ = DatetimeExpander(
            enabled=self.feature_engineering.extract_datetime,
            cyclical=self.feature_engineering.cyclical_datetime,
        )
        X_dt = self.dt_expander_.fit_transform(pd.DataFrame(X))

        self.col_filter_ = TrainOnlyColumnFilter(
            drop_constant=self.feature_selection.drop_constant,
            max_missing_ratio=self.feature_selection.max_missing_ratio,
            max_correlation=self.feature_selection.max_correlation,
            include_features=tuple(self.feature_selection.include_features),
            exclude_features=tuple(self.feature_selection.exclude_features),
        )
        X_filt = self.col_filter_.fit_transform(X_dt)

        self.numeric_cols_ = [
            str(c)
            for c in X_filt.columns
            if pd.api.types.is_numeric_dtype(X_filt[c])
            and not pd.api.types.is_bool_dtype(X_filt[c])
        ]
        non_num_cols = [str(c) for c in X_filt.columns if str(c) not in set(self.numeric_cols_)]

        txt_strat = self.feature_engineering.text_strategy
        if txt_strat == "none":
            self.text_cols_: list[str] = []
        elif self.feature_engineering.text_columns:
            self.text_cols_ = [
                c for c in self.feature_engineering.text_columns if c in set(non_num_cols)
            ]
        else:
            self.text_cols_ = detect_free_text_columns(X_filt, non_num_cols)

        self.categorical_cols_ = [c for c in non_num_cols if c not in set(self.text_cols_)]

        transformers: list[tuple[str, Any, list[str]]] = []
        if self.numeric_cols_:
            num_steps: list[tuple[str, Any]] = []
            if self.cleaning.clip_outliers_iqr:
                num_steps.append(("iqr_clip", IQRClipper()))
            # Always impute if missing strategy set OR adapter cannot handle NaNs natively
            strat = self.cleaning.missing_strategy
            if strat in {"median", "mean", "most_frequent"}:
                num_steps.append(
                    (
                        "imputer",
                        SimpleImputer(
                            strategy=strat,
                            add_indicator=self.feature_engineering.add_missing_indicators,
                        ),
                    )
                )
            elif self.adapter_name in {
                "linear",
                "naive_bayes",
                "knn",
                "svm",
                "decision_tree",
                "random_forest",
                "extra_trees",
                "mlp",
            }:
                num_steps.append(
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            add_indicator=self.feature_engineering.add_missing_indicators,
                        ),
                    )
                )

            if self.feature_engineering.skew_transform == "log1p":
                num_steps.append(("skew", SafeLog1pTransformer()))
            elif self.feature_engineering.skew_transform == "yeo_johnson":
                num_steps.append(
                    ("skew", PowerTransformer(method="yeo-johnson", standardize=False))
                )

            scaling = self._resolve_scaling()
            if scaling == "standard":
                num_steps.append(("scaler", StandardScaler()))
            elif scaling == "robust":
                num_steps.append(("scaler", RobustScaler()))
            elif scaling == "minmax":
                num_steps.append(("scaler", MinMaxScaler()))

            if num_steps:
                transformers.append(("num", Pipeline(num_steps), self.numeric_cols_))
            else:
                transformers.append(("num", "passthrough", self.numeric_cols_))

        if self.categorical_cols_:
            enc_kind = self.feature_engineering.categorical_encoding
            min_freq = self.feature_engineering.rare_category_min_freq or None
            if enc_kind == "ordinal":
                encoder: Any = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    min_frequency=min_freq,
                )
            elif enc_kind == "frequency":
                encoder = FrequencyEncoder(
                    min_frequency=self.feature_engineering.rare_category_min_freq
                )
            else:
                encoder = OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=min_freq,
                )
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", encoder),
                ]
            )
            transformers.append(("cat", cat_pipe, self.categorical_cols_))

        if self.text_cols_:
            resolved_txt_mode = (
                "tfidf_char"
                if self.feature_engineering.text_strategy == "auto"
                else self.feature_engineering.text_strategy
            )
            txt_featurizer = TextColumnFeaturizer(
                strategy=resolved_txt_mode,
                n_components=self.feature_engineering.text_svd_components,
                embedding_model=self.feature_engineering.text_embedding_model,
            )
            transformers.append(("txt", txt_featurizer, self.text_cols_))

        self.ct_ = ColumnTransformer(transformers=transformers, remainder="drop")
        self.ct_.fit(X_filt)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_dt = self.dt_expander_.transform(pd.DataFrame(X))
        X_filt = self.col_filter_.transform(X_dt)
        return np.asarray(self.ct_.transform(X_filt), dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if hasattr(self.ct_, "get_feature_names_out"):
            with contextlib.suppress(Exception):
                return np.asarray(self.ct_.get_feature_names_out(), dtype=object)
        return np.asarray(self.numeric_cols_ + self.categorical_cols_, dtype=object)


def build_feature_pipeline(
    *,
    cleaning: CleaningConfig,
    feature_engineering: FeatureEngineeringConfig,
    feature_selection: FeatureSelectionConfig,
    adapter_name: str,
    task_type: str,
    seed: int = 42,
) -> Pipeline:
    """Build the complete zero-leakage feature engineering + feature selection Pipeline."""
    prep = AdaptiveColumnPreprocessor(
        cleaning=cleaning,
        feature_engineering=feature_engineering,
        feature_selection=feature_selection,
        adapter_name=adapter_name,
    )
    selector = TrainOnlyFeatureSelector(
        method=feature_selection.method,
        top_k=feature_selection.top_k,
        cumulative_importance=feature_selection.cumulative_importance,
        task_type=task_type,
        seed=seed,
    )
    return Pipeline([("prep", prep), ("selector", selector)])
