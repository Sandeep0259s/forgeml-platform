"""Self-contained model bundling (schema, viz_manifest, ONNX/GGUF) & atomic promotion."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import BaseModel, Field

from forgeml.config import ALL_STRUCTURED_ADAPTERS, TABULAR_ADAPTERS, RunConfig
from forgeml.evaluation.evaluator import EvaluationReport
from forgeml.evaluation.gate import GateDecision
from forgeml.trainers.base import DataBundle


class BundleResult(BaseModel):
    """Structured Stage 4 output describing the archived bundle and promotion status."""

    model_id: str
    run_id: str
    bundle_dir: str
    prod_dir: str | None = None
    promoted: bool
    gate_passed: bool
    export_format: str
    exported_artifacts: dict[str, str] = Field(default_factory=dict)
    export_notes: dict[str, str] = Field(default_factory=dict)


def build_input_schema(
    *,
    config: RunConfig,
    data_bundle: DataBundle,
    model_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Generate strict input/output schema.json used by FastAPI serving (422 validation)."""
    if config.task_type == "text_generation":
        properties: dict[str, Any] = {}
        required: list[str] = []
        if config.dataset.messages_column:
            properties["messages"] = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "role": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["role", "content"],
                },
            }
            required.append("messages")
        else:
            prompt_name = config.dataset.prompt_column or "prompt"
            properties[prompt_name] = {"type": "string", "minLength": 1}
            required.append(prompt_name)

        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": f"{config.model_id}_input",
            "model_id": config.model_id,
            "run_id": config.run_id,
            "adapter": config.adapter,
            "task_type": config.task_type,
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    # Tabular schema inferred from training split & metadata
    feature_cols: list[str] = list(model_metadata.get("feature_columns", []))
    train_df = data_bundle.train
    if not feature_cols:
        excluded = {
            c
            for c in (
                config.dataset.target_column,
                config.dataset.group_column,
                "cv_fold",
                *config.dataset.target_columns,
            )
            if c
        }
        feature_cols = [c for c in train_df.columns if c not in excluded]

    properties = {}
    for col in feature_cols:
        if col not in train_df.columns:
            properties[col] = {"type": "number", "nullable": True}
            continue
        series = train_df[col]
        nullable = bool(series.isna().any())
        if pd.api.types.is_bool_dtype(series):
            spec: dict[str, Any] = {"type": "boolean", "nullable": nullable}
        elif pd.api.types.is_integer_dtype(series):
            spec = {"type": "integer", "nullable": nullable}
            non_null = series.dropna()
            if not non_null.empty:
                spec["observed_min"] = int(non_null.min())
                spec["observed_max"] = int(non_null.max())
        elif pd.api.types.is_numeric_dtype(series):
            spec = {"type": "number", "nullable": nullable}
            non_null = series.dropna()
            if not non_null.empty:
                spec["observed_min"] = round(float(non_null.min()), 6)
                spec["observed_max"] = round(float(non_null.max()), 6)
        else:
            spec = {"type": "string", "nullable": nullable}
            non_null = series.dropna().astype(str)
            if not non_null.empty:
                spec["observed_values"] = sorted(non_null.unique().tolist())[:50]
        properties[col] = spec

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{config.model_id}_input",
        "model_id": config.model_id,
        "run_id": config.run_id,
        "adapter": config.adapter,
        "task_type": config.task_type,
        "type": "object",
        "properties": properties,
        "required": feature_cols,
        "additionalProperties": False,
        "output": {
            "task_type": config.task_type,
            "target_column": config.dataset.target_column,
            "classes": model_metadata.get("classes"),
        },
    }


def build_viz_manifest(
    *,
    config: RunConfig,
    eval_report: EvaluationReport,
    bundle_dir: Path,
) -> dict[str, Any]:
    """Generate viz_manifest.json telling frontends how to render predictions & eval plots."""
    if config.task_type == "classification":
        primary_component = "probability_bars"
        attribution_component: str | None = (
            "feature_contributions_bar" if eval_report.feature_importance else None
        )
    elif config.task_type == "multilabel_classification":
        primary_component = "multilabel_probability_bars"
        attribution_component = None
    elif config.task_type == "regression":
        primary_component = "numeric_gauge"
        attribution_component = (
            "feature_contributions_bar" if eval_report.feature_importance else None
        )
    elif config.task_type == "text_generation":
        primary_component = "text_response"
        attribution_component = "citations_list"
    else:
        primary_component = "image_classification_card"
        attribution_component = "heatmap_overlay"

    charts: list[dict[str, str]] = []
    for chart_name, plot_path in eval_report.plot_paths.items():
        rel_path = f"plots/{Path(plot_path).name}"
        charts.append(
            {
                "id": chart_name,
                "title": chart_name.replace("_", " ").title(),
                "type": "image",
                "path": rel_path,
            }
        )

    return {
        "schema_version": "1.0",
        "model_id": config.model_id,
        "run_id": config.run_id,
        "adapter": config.adapter,
        "task_type": config.task_type,
        "prediction_view": {
            "primary_component": primary_component,
            "attribution_component": attribution_component,
        },
        "evaluation_charts": charts,
        "primary_metric": {
            "name": eval_report.primary_metric,
            "score": eval_report.primary_score,
            "higher_is_better": eval_report.higher_is_better,
        },
        "bundle_dir": str(bundle_dir),
    }


def _try_export_onnx(
    *,
    joblib_model_path: Path,
    dest_onnx_path: Path,
    train_df: pd.DataFrame,
) -> tuple[Path | None, str]:
    """Export tabular pipeline to ONNX when skl2onnx/onnxruntime are installed."""
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    except ImportError:
        return None, "skipped_missing_skl2onnx"

    try:
        artifact = joblib.load(joblib_model_path)
        pipeline = artifact["pipeline"]
        feature_cols: list[str] = artifact["feature_columns"]
        initial_types: list[tuple[str, Any]] = []
        for col in feature_cols:
            if col in train_df.columns and pd.api.types.is_numeric_dtype(train_df[col]):
                initial_types.append((col, FloatTensorType([None, 1])))
            else:
                initial_types.append((col, StringTensorType([None, 1])))

        onnx_model = convert_sklearn(pipeline, initial_types=initial_types)
        dest_onnx_path.write_bytes(onnx_model.SerializeToString())

        # Optional runtime verification
        try:
            import onnxruntime as ort

            ort.InferenceSession(str(dest_onnx_path), providers=["CPUExecutionProvider"])
            return dest_onnx_path, "exported_and_verified"
        except ImportError:
            return dest_onnx_path, "exported_unverified_no_onnxruntime"
    except Exception as exc:
        return None, f"skipped_conversion_error: {exc}"


def _try_export_gguf(
    *,
    config: RunConfig,
    model_source_dir: Path,
    dest_bundle_dir: Path,
) -> tuple[Path | None, str]:
    """Optional GGUF export hook invoking local llama.cpp when configured."""
    llama_dir = config.export.llama_cpp_dir
    if not llama_dir:
        return None, "skipped_no_llama_cpp_dir"

    converter = Path(llama_dir) / "convert_hf_to_gguf.py"
    merged_dir = model_source_dir / "merged_model"
    if not converter.exists():
        return None, f"skipped_converter_not_found: {converter}"
    if not merged_dir.exists():
        return None, "skipped_no_merged_hf_weights"

    dest_gguf = dest_bundle_dir / "model.gguf"
    try:
        subprocess.run(
            [
                sys.executable,
                str(converter),
                str(merged_dir),
                "--outfile",
                str(dest_gguf),
                "--outtype",
                "q8_0",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return dest_gguf, "exported"
    except Exception as exc:
        return None, f"skipped_gguf_error: {exc}"


def promote_bundle_atomically(
    *,
    bundle_dir: Path,
    prod_root: Path,
    model_id: str,
    manifest: dict[str, Any],
) -> Path:
    """Atomically promote a self-contained bundle to <prod_root>/<model_id>."""
    prod_root.mkdir(parents=True, exist_ok=True)
    target_dir = prod_root / model_id
    staging_dir = prod_root / f".staging_{model_id}_{manifest['run_id']}"
    backup_dir = prod_root / f".backup_{model_id}_{manifest['run_id']}"

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    shutil.copytree(bundle_dir, staging_dir)

    try:
        if target_dir.exists():
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
    except Exception:
        if backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise
    else:
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

    registry_path = prod_root / "registry.json"
    registry: dict[str, Any] = {}
    if registry_path.exists():
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except Exception:
            registry = {}
    registry[model_id] = {
        "model_id": model_id,
        "run_id": manifest["run_id"],
        "adapter": manifest["adapter"],
        "task_type": manifest["task_type"],
        "primary_metric": manifest["primary_metric"],
        "primary_score": manifest["primary_score"],
        "export_format": manifest["export_format"],
        "promoted_at": manifest["created_at"],
        "prod_path": str(target_dir),
    }
    tmp_registry = prod_root / ".registry.json.tmp"
    tmp_registry.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    tmp_registry.replace(registry_path)

    return target_dir


def package_and_promote(
    *,
    config: RunConfig,
    data_bundle: DataBundle,
    stage_2_output: dict[str, Any],
    eval_report: EvaluationReport,
    gate_decision: GateDecision,
    git_commit: str = "uncommitted",
    bundle_root: str | Path | None = None,
    prod_root: str | Path | None = None,
) -> BundleResult:
    """Create a self-contained versioned bundle and atomically promote iff gate passed."""
    effective_bundle_root = (
        Path(bundle_root) if bundle_root is not None else Path(config.export.bundle_dir)
    )
    effective_prod_root = Path(prod_root) if prod_root is not None else Path(config.export.prod_dir)

    bundle_dir = effective_bundle_root / config.model_id / config.run_id
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    exported_artifacts: dict[str, str] = {}
    export_notes: dict[str, str] = {}

    # 1. Copy model artifacts & load metadata
    model_artifact_dir = Path(stage_2_output.get("artifact_dir", ""))
    model_metadata: dict[str, Any] = {}

    if config.adapter in ALL_STRUCTURED_ADAPTERS:
        src_joblib = Path(stage_2_output["exported_path"])
        dest_joblib = bundle_dir / "model.joblib"
        shutil.copy2(src_joblib, dest_joblib)
        exported_artifacts["joblib"] = str(dest_joblib)

        meta_src = model_artifact_dir / "model_metadata.json"
        if meta_src.exists():
            model_metadata = json.loads(meta_src.read_text(encoding="utf-8"))
            shutil.copy2(meta_src, bundle_dir / "model_metadata.json")

        if config.export.format == "onnx" and config.adapter in TABULAR_ADAPTERS:
            onnx_path, onnx_note = _try_export_onnx(
                joblib_model_path=dest_joblib,
                dest_onnx_path=bundle_dir / "model.onnx",
                train_df=data_bundle.train,
            )
            export_notes["onnx"] = onnx_note
            if onnx_path is not None:
                exported_artifacts["onnx"] = str(onnx_path)
    elif config.adapter == "qlora_sft":
        src_adapter = Path(stage_2_output["exported_path"])
        dest_adapter = bundle_dir / "lora_adapter"
        shutil.copytree(src_adapter, dest_adapter)
        exported_artifacts["lora_adapter"] = str(dest_adapter)

        meta_src = model_artifact_dir / "qlora_metadata.json"
        if meta_src.exists():
            model_metadata = json.loads(meta_src.read_text(encoding="utf-8"))
            shutil.copy2(meta_src, bundle_dir / "qlora_metadata.json")

        if config.export.format == "gguf":
            gguf_path, gguf_note = _try_export_gguf(
                config=config,
                model_source_dir=model_artifact_dir,
                dest_bundle_dir=bundle_dir,
            )
            export_notes["gguf"] = gguf_note
            if gguf_path is not None:
                exported_artifacts["gguf"] = str(gguf_path)

    # 2. Copy evaluation plots, summary, and gate diff
    plots_dest = bundle_dir / "plots"
    if eval_report.plot_paths:
        plots_dest.mkdir(parents=True, exist_ok=True)
        for plot_key, src_plot in eval_report.plot_paths.items():
            src_p = Path(src_plot)
            if src_p.exists():
                dst_p = plots_dest / src_p.name
                shutil.copy2(src_p, dst_p)
                exported_artifacts[f"plot:{plot_key}"] = str(dst_p)

    eval_summary_path = bundle_dir / "eval_summary.json"
    eval_summary_path.write_text(eval_report.model_dump_json(indent=2), encoding="utf-8")
    exported_artifacts["eval_summary"] = str(eval_summary_path)

    eval_diff_path = bundle_dir / "eval_diff.json"
    eval_diff_path.write_text(gate_decision.model_dump_json(indent=2), encoding="utf-8")
    exported_artifacts["eval_diff"] = str(eval_diff_path)

    # 3. Write schema.json and viz_manifest.json
    schema = build_input_schema(
        config=config,
        data_bundle=data_bundle,
        model_metadata=model_metadata,
    )
    schema_path = bundle_dir / "schema.json"
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    exported_artifacts["schema"] = str(schema_path)

    # Save compact training reference stats for live PSI/KS drift monitoring (v2.4)
    if (
        config.adapter != "qlora_sft"
        and data_bundle.train is not None
        and not data_bundle.train.empty
    ):
        from forgeml.monitoring.drift import build_reference_profile

        excluded_cols = {
            c
            for c in (
                config.dataset.target_column,
                config.dataset.group_column,
                "cv_fold",
                *config.dataset.target_columns,
            )
            if c
        }
        ref_profile = build_reference_profile(
            data_bundle.train,
            exclude_columns=excluded_cols,
        )
        ref_path = bundle_dir / "reference_stats.json"
        ref_path.write_text(json.dumps(ref_profile, indent=2), encoding="utf-8")
        exported_artifacts["reference_stats"] = str(ref_path)

    viz_manifest = build_viz_manifest(
        config=config,
        eval_report=eval_report,
        bundle_dir=bundle_dir,
    )
    viz_path = bundle_dir / "viz_manifest.json"
    viz_path.write_text(json.dumps(viz_manifest, indent=2), encoding="utf-8")
    exported_artifacts["viz_manifest"] = str(viz_path)

    # 4. Write bundle_manifest.json
    created_at = datetime.now(UTC).isoformat()
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "model_id": config.model_id,
        "run_id": config.run_id,
        "model_version": config.run_id,
        "adapter": config.adapter,
        "task_type": config.task_type,
        "export_format": config.export.format,
        "primary_metric": eval_report.primary_metric,
        "primary_score": eval_report.primary_score,
        "higher_is_better": eval_report.higher_is_better,
        "decision_threshold": eval_report.decision_threshold,
        "latency_ms": eval_report.latency_ms,
        "gate_passed": gate_decision.passed,
        "promoted": gate_decision.passed,
        "dataset_hash": data_bundle.dataset_hash,
        "git_commit": git_commit,
        "created_at": created_at,
        "export_notes": export_notes,
        "files": {k: Path(v).name for k, v in exported_artifacts.items()},
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    exported_artifacts["bundle_manifest"] = str(manifest_path)

    # 5. Promote atomically ONLY if gate passed
    promoted_path: Path | None = None
    if gate_decision.passed:
        promoted_path = promote_bundle_atomically(
            bundle_dir=bundle_dir,
            prod_root=effective_prod_root,
            model_id=config.model_id,
            manifest=manifest,
        )

    return BundleResult(
        model_id=config.model_id,
        run_id=config.run_id,
        bundle_dir=str(bundle_dir),
        prod_dir=str(promoted_path) if promoted_path is not None else None,
        promoted=promoted_path is not None,
        gate_passed=gate_decision.passed,
        export_format=config.export.format,
        exported_artifacts=exported_artifacts,
        export_notes=export_notes,
    )
