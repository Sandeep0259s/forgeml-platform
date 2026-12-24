"""Prefect DAG wiring Stages 1 -> 4 (Validate, Train, Eval/Gate, Bundle/Promote + MLflow)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import yaml
from prefect import flow, task

from forgeml.config import RunConfig
from forgeml.data.validate import DataValidationError, validate_and_prepare_splits
from forgeml.evaluation.evaluator import EvaluationReport, evaluate_candidate
from forgeml.evaluation.gate import GateDecision, run_promotion_gate
from forgeml.export.bundle import package_and_promote
from forgeml.progress import get_active_progress
from forgeml.trainers.base import load_data_bundle
from forgeml.trainers.registry import create_trainer


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "uncommitted"
    except Exception:
        return "uncommitted"


@task(name="stage-1-validate-and-split")
def validate_and_split_stage(
    config: RunConfig,
    processed_root: str | Path = "data/processed",
) -> dict[str, Any]:
    """Stage 1: DVC/SHA hash, schema validation, cleaning, and split-leakage checks."""
    if config.dry_run:
        return {
            "stage": "validate_and_split",
            "status": "dry_run_ok",
            "dataset_path": config.dataset.path,
            "split_strategy": config.dataset.split_strategy,
        }

    out_dir = Path(processed_root) / config.model_id / config.run_id
    _, report = validate_and_prepare_splits(config, output_dir=out_dir)
    return {
        "stage": "validate_and_split",
        "status": "ok",
        "dataset_hash": report.dataset_hash,
        "dvc_tracked": report.dvc_tracked,
        "row_counts": report.row_counts,
        "processed_paths": report.processed_paths,
        "warnings": report.warnings,
        "report_path": str(out_dir / "validation_report.json"),
    }


@task(name="stage-2-train-adapter")
def train_stage(
    config: RunConfig,
    validated: dict[str, Any],
    artifact_root: str | Path = "artifacts/models",
    trainer_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 2: Train selected adapter via registry and track loss, metrics, and peak VRAM."""
    if config.dry_run:
        return {
            "stage": "train",
            "status": "dry_run_ok",
            "adapter": config.adapter,
            "peak_vram_mb": 0.0,
            "input_status": validated["status"],
        }

    bundle = load_data_bundle(
        validated["processed_paths"],
        dataset_hash=validated.get("dataset_hash", ""),
    )
    trainer = create_trainer(config, **(trainer_kwargs or {}))
    result = trainer.fit(bundle)

    model_out_dir = Path(artifact_root) / config.model_id / config.run_id
    exported_path = trainer.export(model_out_dir)

    return {
        "stage": "train",
        "status": "ok",
        "adapter": result.adapter,
        "train_loss": result.train_loss,
        "val_loss": result.val_loss,
        "metrics": result.metrics,
        "cv_metrics": result.cv_metrics,
        "peak_vram_mb": result.peak_vram_mb,
        "training_time_sec": result.training_time_sec,
        "device_used": result.device_used,
        "loss_history": result.loss_history,
        "exported_path": str(exported_path),
        "artifact_dir": str(model_out_dir),
    }


@task(name="stage-3-evaluate-and-gate")
def evaluate_and_gate_stage(
    config: RunConfig,
    validated: dict[str, Any],
    trained: dict[str, Any],
    eval_root: str | Path = "artifacts/eval",
    prod_root: str | Path | None = None,
) -> dict[str, Any]:
    """Stage 3: Evaluate candidate metrics/plots and apply baseline promotion gate."""
    if config.dry_run:
        return {
            "stage": "evaluate_and_gate",
            "status": "dry_run_ok",
            "primary_metric": config.evaluation.primary_metric,
            "gate_passed": True,
            "adapter": trained["adapter"],
        }

    bundle = load_data_bundle(
        validated["processed_paths"],
        dataset_hash=validated.get("dataset_hash", ""),
    )
    eval_dir = Path(eval_root) / config.model_id / config.run_id
    report = evaluate_candidate(
        config=config,
        data_bundle=bundle,
        stage_2_output=trained,
        output_dir=eval_dir,
    )
    decision = run_promotion_gate(
        config=config,
        candidate_report=report,
        prod_dir=prod_root,
        output_dir=eval_dir,
    )
    return {
        "stage": "evaluate_and_gate",
        "status": "ok" if decision.passed else "rejected",
        "primary_metric": report.primary_metric,
        "primary_score": report.primary_score,
        "baseline_score": decision.baseline_score,
        "delta": decision.delta,
        "gate_passed": decision.passed,
        "reason": decision.reason,
        "eval_dir": str(eval_dir),
        "eval_report": report.model_dump(mode="json"),
        "gate_decision": decision.model_dump(mode="json"),
        "adapter": trained["adapter"],
    }


@task(name="stage-4-bundle-and-promote")
def bundle_and_promote_stage(
    config: RunConfig,
    validated: dict[str, Any],
    trained: dict[str, Any],
    gated: dict[str, Any],
    git_commit: str = "uncommitted",
    bundle_root: str | Path | None = None,
    prod_root: str | Path | None = None,
) -> dict[str, Any]:
    """Stage 4: Export self-contained bundle (schema, viz_manifest, ONNX/GGUF) & promote."""
    if config.dry_run:
        return {
            "stage": "bundle_and_promote",
            "status": "dry_run_ok",
            "export_format": config.export.format,
            "promoted": False,
            "gate_passed": gated["gate_passed"],
        }

    data_bundle = load_data_bundle(
        validated["processed_paths"],
        dataset_hash=validated.get("dataset_hash", ""),
    )
    eval_report = EvaluationReport.model_validate(gated["eval_report"])
    gate_decision = GateDecision.model_validate(gated["gate_decision"])

    result = package_and_promote(
        config=config,
        data_bundle=data_bundle,
        stage_2_output=trained,
        eval_report=eval_report,
        gate_decision=gate_decision,
        git_commit=git_commit,
        bundle_root=bundle_root,
        prod_root=prod_root,
    )
    return {
        "stage": "bundle_and_promote",
        "status": "promoted" if result.promoted else "archived_rejected",
        "export_format": result.export_format,
        "bundle_dir": result.bundle_dir,
        "prod_dir": result.prod_dir,
        "promoted": result.promoted,
        "gate_passed": result.gate_passed,
        "export_notes": result.export_notes,
        "exported_artifacts": result.exported_artifacts,
    }


def _log_stage2_to_mlflow(stage_2: dict[str, Any]) -> None:
    metrics_to_log: dict[str, float] = {
        "peak_vram_mb": float(stage_2.get("peak_vram_mb", 0.0)),
    }
    if stage_2.get("training_time_sec") is not None:
        metrics_to_log["training_time_sec"] = float(stage_2["training_time_sec"])
    if stage_2.get("train_loss") is not None:
        metrics_to_log["train_loss"] = float(stage_2["train_loss"])
    if stage_2.get("val_loss") is not None:
        metrics_to_log["val_loss"] = float(stage_2["val_loss"])
    for key, val in stage_2.get("metrics", {}).items():
        metrics_to_log[key] = float(val)
    for key, val in stage_2.get("cv_metrics", {}).items():
        metrics_to_log[key] = float(val)
    mlflow.log_metrics(metrics_to_log)

    for entry in stage_2.get("loss_history", []):
        step = int(entry.get("step", 0))
        if "train_loss" in entry:
            mlflow.log_metric("train_loss_curve", float(entry["train_loss"]), step=step)
        if "val_loss" in entry:
            mlflow.log_metric("val_loss_curve", float(entry["val_loss"]), step=step)

    if stage_2.get("device_used"):
        mlflow.set_tag("forgeml.device", str(stage_2["device_used"]))

    artifact_dir = stage_2.get("artifact_dir")
    if artifact_dir and Path(artifact_dir).exists():
        mlflow.log_artifacts(artifact_dir, artifact_path="model")


def _log_stage3_to_mlflow(stage_3: dict[str, Any]) -> None:
    if stage_3.get("status") == "dry_run_ok":
        return
    mlflow.log_metrics(
        {
            "primary_score": float(stage_3["primary_score"]),
            "gate_delta": float(stage_3["delta"]),
            "gate_passed": 1.0 if stage_3["gate_passed"] else 0.0,
        }
    )
    if stage_3.get("baseline_score") is not None:
        mlflow.log_metric("baseline_score", float(stage_3["baseline_score"]))
    mlflow.set_tag("forgeml.gate_passed", str(stage_3["gate_passed"]))
    mlflow.set_tag("forgeml.gate_reason", str(stage_3.get("reason", "")))

    eval_dir = stage_3.get("eval_dir")
    if eval_dir and Path(eval_dir).exists():
        mlflow.log_artifacts(eval_dir, artifact_path="evaluation")


def _log_stage4_to_mlflow(stage_4: dict[str, Any]) -> None:
    if stage_4.get("status") == "dry_run_ok":
        return
    mlflow.set_tag("forgeml.promoted", str(stage_4["promoted"]))
    if stage_4.get("prod_dir"):
        mlflow.set_tag("forgeml.prod_dir", str(stage_4["prod_dir"]))
    bundle_dir = stage_4.get("bundle_dir")
    if bundle_dir and Path(bundle_dir).exists():
        for fname in ("bundle_manifest.json", "schema.json", "viz_manifest.json"):
            fpath = Path(bundle_dir) / fname
            if fpath.exists():
                mlflow.log_artifact(str(fpath), artifact_path="bundle")


@flow(name="forgeml-train-promote")
def train_promote_flow(
    config: RunConfig,
    processed_root: str | Path = "data/processed",
    artifact_root: str | Path = "artifacts/models",
    eval_root: str | Path = "artifacts/eval",
    bundle_root: str | Path | None = None,
    prod_root: str | Path | None = None,
    stop_after_stage: int = 4,
    trainer_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute ForgeML stages 1 -> stop_after_stage and log lineage & metrics to MLflow."""
    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)
    git_commit = _current_git_commit()

    with mlflow.start_run(run_name=config.run_id) as active_run:
        params: dict[str, Any] = {
            "run_id": config.run_id,
            "model_id": config.model_id,
            "adapter": config.adapter,
            "task_type": config.task_type,
            "seed": config.seed,
            "dry_run": config.dry_run,
            "split_strategy": config.dataset.split_strategy,
            "primary_metric": config.evaluation.primary_metric,
            "export_format": config.export.format,
            "git_commit": git_commit,
        }
        for hp_key, hp_val in config.hyperparameters.items():
            params[f"hp.{hp_key}"] = str(hp_val)
        mlflow.log_params(params)

        with tempfile.TemporaryDirectory() as tmpdir:
            compiled_path = Path(tmpdir) / f"{config.run_id}.yaml"
            compiled_path.write_text(
                yaml.safe_dump(config.model_dump(mode="json", exclude_none=True), sort_keys=False),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(compiled_path), artifact_path="config")

        stages: list[dict[str, Any]] = []
        tracker = get_active_progress()

        if tracker is not None:
            tracker.start_stage(
                1, f"Validating schema, cleaning & checking leakage ({config.dataset.path})..."
            )
        try:
            stage_1 = validate_and_split_stage(config, processed_root=processed_root)
        except DataValidationError as exc:
            mlflow.set_tag("forgeml.status", "failed_stage_1_validation")
            if tracker is not None:
                tracker.fail(f"Stage 1 validation failed: {exc}")
            raise
        stages.append(stage_1)
        if tracker is not None:
            counts = stage_1.get("row_counts", {})
            tracker.finish_stage(
                1,
                f"Validated splits={counts} · hash={stage_1.get('dataset_hash', 'dry_run')}",
            )

        if "dataset_hash" in stage_1:
            mlflow.log_param("dataset_hash", stage_1["dataset_hash"])
            mlflow.log_param("dvc_tracked", stage_1["dvc_tracked"])
        if "report_path" in stage_1 and Path(stage_1["report_path"]).exists():
            mlflow.log_artifact(stage_1["report_path"], artifact_path="validation")

        if stop_after_stage >= 2:
            if tracker is not None:
                tracker.start_stage(2, f"Training {config.adapter} ({config.task_type})...")
            stage_2 = train_stage(
                config,
                stage_1,
                artifact_root=artifact_root,
                trainer_kwargs=trainer_kwargs,
            )
            stages.append(stage_2)
            _log_stage2_to_mlflow(stage_2)
            if tracker is not None:
                tracker.update_metrics(
                    {
                        "train_loss": stage_2.get("train_loss"),
                        "val_loss": stage_2.get("val_loss"),
                        "peak_vram_mb": stage_2.get("peak_vram_mb", 0.0),
                        "device_used": stage_2.get("device_used", "cpu"),
                    }
                )
                tracker.finish_stage(
                    2,
                    f"Trained {config.adapter} on {stage_2.get('device_used', 'cpu')} "
                    f"in {stage_2.get('training_time_sec', 0.0):.2f}s",
                )
        else:
            stage_2 = {}

        if stop_after_stage >= 3:
            if tracker is not None:
                tracker.start_stage(
                    3, "Computing metrics, SHAP importances, plots & promotion gate..."
                )
            stage_3 = evaluate_and_gate_stage(
                config,
                stage_1,
                stage_2,
                eval_root=eval_root,
                prod_root=prod_root,
            )
            stages.append(stage_3)
            _log_stage3_to_mlflow(stage_3)
            if tracker is not None:
                gate_ok = bool(stage_3.get("gate_passed", True))
                tracker.update_metrics(
                    {
                        "primary_metric": stage_3.get("primary_metric"),
                        "primary_score": stage_3.get("primary_score"),
                        "baseline_score": stage_3.get("baseline_score"),
                        "gate_delta": stage_3.get("delta"),
                    }
                )
                tracker.finish_stage(
                    3,
                    str(stage_3.get("reason", "Evaluation complete")),
                    status="completed" if gate_ok else "rejected",
                )
        else:
            stage_3 = {}

        if stop_after_stage >= 4:
            if tracker is not None:
                tracker.start_stage(
                    4, f"Packaging {config.export.format} bundle & checking prod/{config.model_id}"
                )
            stage_4 = bundle_and_promote_stage(
                config,
                stage_1,
                stage_2,
                stage_3,
                git_commit=git_commit,
                bundle_root=bundle_root,
                prod_root=prod_root,
            )
            stages.append(stage_4)
            _log_stage4_to_mlflow(stage_4)
            if tracker is not None:
                promoted = bool(stage_4.get("promoted", False))
                tracker.finish_stage(
                    4,
                    f"Promoted to prod/{config.model_id}"
                    if promoted
                    else f"Archived rejected bundle at {stage_4.get('bundle_dir', '')}",
                    status="completed" if promoted else "rejected",
                )
        else:
            stage_4 = {}

        if config.dry_run:
            mlflow.log_metric("dry_run_stages_completed", float(len(stages)))
            status = "dry_run_completed"
        elif len(stages) == 4:
            status = "promoted" if stage_4.get("promoted") else "rejected_by_gate"
        else:
            status = f"completed_stage_{len(stages)}"

        mlflow.set_tag("forgeml.status", status)

        return {
            "status": status,
            "run_id": config.run_id,
            "model_id": config.model_id,
            "mlflow_run_id": active_run.info.run_id,
            "tracking_uri": config.mlflow.tracking_uri,
            "gate_passed": stage_3.get("gate_passed"),
            "promoted": stage_4.get("promoted", False),
            "stages": stages,
        }
