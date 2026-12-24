"""Prediction, metric, eval diff, and visualization plot generation (Iteration 4)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from forgeml.config import TABULAR_ADAPTERS, RunConfig
from forgeml.trainers.base import DataBundle


class EvaluationReport(BaseModel):
    """Structured Stage 3 evaluation output saved to eval_summary.json."""

    model_id: str
    run_id: str
    adapter: str
    task_type: str
    eval_split: str
    primary_metric: str
    primary_score: float
    higher_is_better: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    feature_importance: dict[str, float] = Field(default_factory=dict)
    feature_selection: dict[str, Any] = Field(default_factory=dict)
    plot_paths: dict[str, str] = Field(default_factory=dict)
    sample_predictions: list[dict[str, Any]] = Field(default_factory=list)


def _select_eval_split(data_bundle: DataBundle) -> str:
    if data_bundle.test is not None and not data_bundle.test.empty:
        return "test"
    if data_bundle.val is not None and not data_bundle.val.empty:
        return "val"
    return "train"


def _extract_primary_score(
    primary_metric: str,
    metrics: dict[str, float],
    cv_metrics: dict[str, float],
) -> float:
    candidates = [
        primary_metric,
        f"test_{primary_metric}",
        f"val_{primary_metric}",
        f"cv_{primary_metric}",
    ]
    for key in candidates:
        if key in metrics:
            return float(metrics[key])
        if key in cv_metrics:
            return float(cv_metrics[key])
    raise KeyError(
        f"Primary metric '{primary_metric}' not found in metrics={sorted(metrics)} "
        f"or cv_metrics={sorted(cv_metrics)}."
    )


def _extract_tabular_feature_importance(
    pipeline: Any,
    feature_columns: list[str],
    X_sample: pd.DataFrame,
) -> dict[str, float]:
    """Extract SHAP or estimator feature importances mapped back to transformed/raw features."""
    if pipeline is None:
        return {}

    preprocessor = pipeline.named_steps.get("preprocessor")
    estimator = pipeline.named_steps.get("estimator")
    if estimator is None:
        return {}

    # Try SHAP first if installed and estimator is tree-based
    with contextlib.suppress(Exception):
        import shap

        if preprocessor is not None and not X_sample.empty:
            X_t = preprocessor.transform(X_sample.iloc[: min(len(X_sample), 100)])
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(X_t)
            if isinstance(shap_vals, list):
                mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
            else:
                arr = np.abs(np.asarray(shap_vals))
                mean_abs = arr.mean(axis=(0, 2)) if arr.ndim == 3 else arr.mean(axis=0)
            names = _get_transformed_feature_names(preprocessor, feature_columns, len(mean_abs))
            return {
                str(n): round(float(v), 6)
                for n, v in sorted(zip(names, mean_abs, strict=False), key=lambda kv: -kv[1])[:20]
            }

    # Fall back to model.feature_importances_ or coef_
    raw_imp: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.abs(np.asarray(estimator.coef_, dtype=float))
        raw_imp = coef.mean(axis=0) if coef.ndim > 1 else coef

    if raw_imp is None or raw_imp.size == 0:
        return {}

    names = _get_transformed_feature_names(preprocessor, feature_columns, len(raw_imp))
    return {
        str(n): round(float(v), 6)
        for n, v in sorted(zip(names, raw_imp, strict=False), key=lambda kv: -kv[1])[:20]
    }


def _get_transformed_feature_names(
    preprocessor: Any,
    fallback_columns: list[str],
    expected_len: int,
) -> list[str]:
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        with contextlib.suppress(Exception):
            names = [str(n) for n in preprocessor.get_feature_names_out()]
            if len(names) == expected_len:
                return names
    if len(fallback_columns) == expected_len:
        return list(fallback_columns)
    return [f"feature_{i}" for i in range(expected_len)]


def _generate_tabular_plots(
    *,
    plots_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: list[Any] | None,
    feature_importance: dict[str, float],
    task_type: str,
) -> dict[str, str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return saved

    if task_type == "classification":
        # 1. Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        if classes and len(classes) == cm.shape[0]:
            ticks = range(len(classes))
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(c) for c in classes], rotation=45, ha="right")
            ax.set_yticks(ticks)
            ax.set_yticklabels([str(c) for c in classes])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.tight_layout()
        cm_path = plots_dir / "confusion_matrix.png"
        fig.savefig(cm_path, dpi=120)
        plt.close(fig)
        saved["confusion_matrix"] = str(cm_path)

        # 2. Binary or Multiclass OVR ROC & PR curves
        if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] == 2:
            pos_prob = y_proba[:, 1]
            with contextlib.suppress(ValueError):
                fpr, tpr, _ = roc_curve(y_true, pos_prob)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(fpr, tpr, label="Candidate")
                ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.set_title("ROC Curve")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.legend()
                fig.tight_layout()
                roc_path = plots_dir / "roc_curve.png"
                fig.savefig(roc_path, dpi=120)
                plt.close(fig)
                saved["roc_curve"] = str(roc_path)

                precision, recall, _ = precision_recall_curve(y_true, pos_prob)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(recall, precision, label="Candidate")
                ax.set_title("Precision-Recall Curve")
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.legend()
                fig.tight_layout()
                pr_path = plots_dir / "pr_curve.png"
                fig.savefig(pr_path, dpi=120)
                plt.close(fig)
                saved["pr_curve"] = str(pr_path)
        elif y_proba is not None and y_proba.ndim == 2 and 2 < y_proba.shape[1] <= 10:
            n_cls = y_proba.shape[1]
            y_bin = label_binarize(y_true, classes=list(range(n_cls)))
            with contextlib.suppress(ValueError):
                fig, ax = plt.subplots(figsize=(5.5, 4.2))
                for idx in range(n_cls):
                    if y_bin[:, idx].sum() == 0:
                        continue
                    fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
                    lbl = str(classes[idx]) if classes and idx < len(classes) else f"class_{idx}"
                    ax.plot(fpr, tpr, label=lbl)
                ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.set_title("Multiclass ROC Curve (One-vs-Rest)")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.legend(fontsize=8)
                fig.tight_layout()
                roc_path = plots_dir / "roc_curve.png"
                fig.savefig(roc_path, dpi=120)
                plt.close(fig)
                saved["roc_curve"] = str(roc_path)
    elif task_type == "multilabel_classification":
        if classes and y_true.ndim == 2:
            per_label_f1 = [
                float(f1_score(y_true[:, j], y_pred[:, j], zero_division=0))
                for j in range(min(len(classes), y_true.shape[1]))
            ]
            fig, ax = plt.subplots(figsize=(6, max(3.5, 0.4 * len(per_label_f1))))
            ax.barh([str(c) for c in classes[: len(per_label_f1)]], per_label_f1)
            ax.set_xlim(0.0, 1.0)
            ax.set_title("Per-Label F1 Score")
            ax.set_xlabel("F1 Score")
            fig.tight_layout()
            ml_path = plots_dir / "per_label_f1.png"
            fig.savefig(ml_path, dpi=120)
            plt.close(fig)
            saved["per_label_f1"] = str(ml_path)
    else:
        # Regression actual vs predicted + residuals
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_true, y_pred, alpha=0.7)
        lo = float(min(np.min(y_true), np.min(y_pred)))
        hi = float(max(np.max(y_true), np.max(y_pred)))
        ax.plot([lo, hi], [lo, hi], "--", color="gray")
        ax.set_title("Actual vs. Predicted")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        fig.tight_layout()
        reg_path = plots_dir / "actual_vs_predicted.png"
        fig.savefig(reg_path, dpi=120)
        plt.close(fig)
        saved["actual_vs_predicted"] = str(reg_path)

        residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(residuals, bins=25, alpha=0.8)
        ax.axvline(0.0, color="gray", linestyle="--")
        ax.set_title("Residual Distribution (Actual - Predicted)")
        ax.set_xlabel("Residual")
        ax.set_ylabel("Count")
        fig.tight_layout()
        res_path = plots_dir / "residuals.png"
        fig.savefig(res_path, dpi=120)
        plt.close(fig)
        saved["residuals"] = str(res_path)

    # 3. Feature importance bar chart
    if feature_importance:
        top_items = list(feature_importance.items())[:12]
        labels = [k for k, _ in reversed(top_items)]
        values = [v for _, v in reversed(top_items)]
        fig, ax = plt.subplots(figsize=(6, max(3.5, 0.35 * len(labels))))
        ax.barh(labels, values)
        ax.set_title("Feature Importance")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fi_path = plots_dir / "feature_importance.png"
        fig.savefig(fi_path, dpi=120)
        plt.close(fig)
        saved["feature_importance"] = str(fi_path)

    return saved


def _generate_loss_curve_plot(
    plots_dir: Path,
    loss_history: list[dict[str, float]],
) -> str | None:
    if not loss_history:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    plots_dir.mkdir(parents=True, exist_ok=True)
    steps = [entry.get("step", float(i)) for i, entry in enumerate(loss_history)]
    train_vals = [entry.get("train_loss") for entry in loss_history]
    val_vals = [entry.get("val_loss") for entry in loss_history]

    fig, ax = plt.subplots(figsize=(6, 4))
    if any(v is not None for v in train_vals):
        t_pts = [(s, v) for s, v in zip(steps, train_vals, strict=True) if v is not None]
        ax.plot([p[0] for p in t_pts], [p[1] for p in t_pts], label="train_loss")
    if any(v is not None for v in val_vals):
        v_pts = [(s, v) for s, v in zip(steps, val_vals, strict=True) if v is not None]
        ax.plot([p[0] for p in v_pts], [p[1] for p in v_pts], label="val_loss")
    ax.set_title("Training & Validation Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    out_path = plots_dir / "loss_curve.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return str(out_path)


def evaluate_candidate(
    *,
    config: RunConfig,
    data_bundle: DataBundle,
    stage_2_output: dict[str, Any],
    output_dir: str | Path,
) -> EvaluationReport:
    """Evaluate a trained candidate, generate plots/importances, and write eval_summary.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"

    eval_split = _select_eval_split(data_bundle)
    metrics = {k: float(v) for k, v in stage_2_output.get("metrics", {}).items()}
    cv_metrics = {k: float(v) for k, v in stage_2_output.get("cv_metrics", {}).items()}
    loss_history = stage_2_output.get("loss_history", [])

    plot_paths: dict[str, str] = {}
    loss_plot = _generate_loss_curve_plot(plots_dir, loss_history)
    if loss_plot:
        plot_paths["loss_curve"] = loss_plot

    feature_importance: dict[str, float] = {}
    feature_selection_report: dict[str, Any] = {}
    sample_predictions: list[dict[str, Any]] = []

    exported_path = Path(stage_2_output.get("exported_path", ""))
    if config.adapter in TABULAR_ADAPTERS and exported_path.is_file():
        artifact = joblib.load(exported_path)
        pipeline = artifact["pipeline"]
        label_encoder = artifact.get("label_encoder")
        mlb = artifact.get("mlb")
        ml_classes = artifact.get("multilabel_classes") or []
        feature_cols = artifact["feature_columns"]
        feature_selection_report = artifact.get("feature_selection_report") or {}
        target_col = config.dataset.target_column
        target_cols = config.dataset.target_columns
        eval_df = data_bundle.splits[eval_split]

        if config.task_type == "multilabel_classification":
            X_eval = eval_df[feature_cols]
            if target_cols:
                y_true = eval_df[target_cols].fillna(0).astype(int).to_numpy()
            elif target_col and mlb is not None:
                delim = config.dataset.label_delimiter
                parsed = [
                    [lbl.strip() for lbl in str(v).split(delim) if lbl.strip()]
                    if pd.notna(v) and str(v).strip()
                    else []
                    for v in eval_df[target_col].tolist()
                ]
                y_true = mlb.transform(parsed)
            else:
                y_true = np.zeros((len(eval_df), len(ml_classes)), dtype=int)
            y_pred = np.asarray(pipeline.predict(X_eval), dtype=int)
            tabular_plots = _generate_tabular_plots(
                plots_dir=plots_dir,
                y_true=y_true,
                y_pred=y_pred,
                y_proba=None,
                classes=ml_classes,
                feature_importance={},
                task_type=config.task_type,
            )
            plot_paths.update(tabular_plots)
            for idx in range(min(10, len(eval_df))):
                sample_predictions.append(
                    {
                        "row": idx,
                        "actual": [ml_classes[j] for j in range(len(ml_classes)) if y_true[idx, j]],
                        "predicted": [
                            ml_classes[j] for j in range(len(ml_classes)) if y_pred[idx, j]
                        ],
                    }
                )
        elif target_col and target_col in eval_df.columns:
            X_eval = eval_df[feature_cols]
            if label_encoder is not None:
                y_true = label_encoder.transform(eval_df[target_col].to_numpy())
                classes = label_encoder.classes_.tolist()
            else:
                y_true = eval_df[target_col].to_numpy(dtype=float)
                classes = None
            y_pred = pipeline.predict(X_eval)
            y_proba = None
            if config.task_type == "classification" and hasattr(pipeline, "predict_proba"):
                with contextlib.suppress(Exception):
                    y_proba = pipeline.predict_proba(X_eval)

            feature_importance = _extract_tabular_feature_importance(pipeline, feature_cols, X_eval)
            tabular_plots = _generate_tabular_plots(
                plots_dir=plots_dir,
                y_true=y_true,
                y_pred=y_pred,
                y_proba=y_proba,
                classes=classes,
                feature_importance=feature_importance,
                task_type=config.task_type,
            )
            plot_paths.update(tabular_plots)

            # Save up to 10 sample predictions for auditability
            for idx in range(min(10, len(eval_df))):
                actual_val = eval_df[target_col].iloc[idx]
                pred_val = (
                    label_encoder.inverse_transform([y_pred[idx]])[0]
                    if label_encoder is not None
                    else float(y_pred[idx])
                )
                entry: dict[str, Any] = {
                    "row": idx,
                    "actual": actual_val.item() if hasattr(actual_val, "item") else actual_val,
                    "predicted": pred_val.item() if hasattr(pred_val, "item") else pred_val,
                }
                if y_proba is not None:
                    entry["confidence"] = round(float(np.max(y_proba[idx])), 4)
                sample_predictions.append(entry)
    elif config.adapter == "qlora_sft":
        eval_df = data_bundle.splits[eval_split]
        prompt_col = config.dataset.prompt_column
        target_col = config.dataset.target_column
        if prompt_col and target_col and prompt_col in eval_df.columns:
            for idx in range(min(5, len(eval_df))):
                sample_predictions.append(
                    {
                        "row": idx,
                        "prompt": str(eval_df[prompt_col].iloc[idx])[:200],
                        "reference": str(eval_df[target_col].iloc[idx])[:200],
                    }
                )

    primary_score = _extract_primary_score(
        config.evaluation.primary_metric,
        metrics=metrics,
        cv_metrics=cv_metrics,
    )

    report = EvaluationReport(
        model_id=config.model_id,
        run_id=config.run_id,
        adapter=config.adapter,
        task_type=config.task_type,
        eval_split=eval_split,
        primary_metric=config.evaluation.primary_metric,
        primary_score=primary_score,
        higher_is_better=config.evaluation.higher_is_better,
        metrics=metrics,
        cv_metrics=cv_metrics,
        feature_importance=feature_importance,
        feature_selection=feature_selection_report,
        plot_paths=plot_paths,
        sample_predictions=sample_predictions,
    )

    (out_dir / "eval_summary.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if sample_predictions:
        (out_dir / "sample_predictions.json").write_text(
            json.dumps(sample_predictions, indent=2, default=str),
            encoding="utf-8",
        )
    return report
