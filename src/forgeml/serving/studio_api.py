"""Backend API router powering the unified MLflow-style ForgeML Studio web UI."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse, StreamingResponse
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from forgeml.cloud import pull_bundle_from_remote, sync_bundle_to_remote
from forgeml.config import (
    AdapterName,
    CleaningConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    FeatureSelectionConfig,
    HardwareConfig,
    MLflowConfig,
    TaskType,
    load_config,
)
from forgeml.monitoring.drift import compute_drift_report
from forgeml.progress import (
    RunProgressRegistry,
    reset_active_progress,
    set_active_progress,
)
from forgeml.retrieval import RetrievalConfig, build_candidate_pairs
from forgeml.serving.app import ModelBundleStore
from forgeml.tournament import TournamentRequest, run_auto_tournament
from forgeml.trainers.registry import list_adapters
from forgeml.trainers.tabular_trainer import list_tabular_models
from forgeml.wizard.compiler import (
    compile_run_config,
    diff_config_yaml,
    render_config_yaml,
    write_compiled_config,
)
from forgeml.wizard.profiler import preview_dataset_cleaning, profile_dataset
from forgeml.wizard.recommender import recommend_configuration


class ProfileRequest(BaseModel):
    dataset_path: str
    target_column: str | None = None
    group_column: str | None = None
    adapter: AdapterName = "xgboost_clf"
    task_type: TaskType = "classification"
    vram_gb: float = 12.0
    max_rows: int | None = None


class CleaningPreviewRequest(BaseModel):
    dataset_path: str
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    target_column: str | None = None
    group_column: str | None = None
    max_rows: int | None = None


class CompileOrRunRequest(BaseModel):
    run_id: str
    model_id: str
    dataset_path: str
    adapter: AdapterName = "xgboost"
    task_type: TaskType = "classification"
    target_column: str | None = None
    target_columns: list[str] = Field(default_factory=list)
    label_delimiter: str = ","
    prompt_column: str | None = None
    messages_column: str | None = None
    group_column: str | None = None
    time_column: str | None = None
    entity_id_column: str | None = None
    max_rows: int | None = None
    split_strategy: str | None = None
    test_size: float | None = None
    val_size: float | None = None
    n_splits: int | None = None
    cleaning: CleaningConfig | None = None
    feature_engineering: FeatureEngineeringConfig | None = None
    feature_selection: FeatureSelectionConfig | None = None
    hyperparameters: dict[str, Any] | None = None
    evaluation: EvaluationConfig | None = None
    export: ExportConfig | None = None
    vram_gb: float = 12.0
    seed: int = 42
    save: bool = False


def _preprocessing_verdict(profile: Any, target_column: str | None) -> dict[str, Any]:
    total_missing = sum(c.missing_count for c in profile.columns)
    cat_cols = [
        c.name
        for c in profile.columns
        if c.inferred_kind == "categorical" and c.name != target_column
    ]
    reasons: list[str] = []
    if total_missing > 0:
        reasons.append(f"{total_missing} missing cell(s) — train-only imputation recommended")
    if profile.duplicate_rows > 0:
        reasons.append(
            f"{profile.duplicate_rows} exact duplicate row(s) — deduplication recommended"
        )
    if cat_cols:
        reasons.append(
            f"{len(cat_cols)} categorical column(s) ({', '.join(cat_cols[:4])}) — "
            "OneHotEncoder bundled"
        )
    if profile.outliers_flagged > 0:
        reasons.append(f"{profile.outliers_flagged} row(s) with IQR numeric outliers flagged")
    if profile.is_imbalanced and profile.minority_class_ratio is not None:
        reasons.append(
            f"Class imbalance ({profile.minority_class_ratio:.1%} minority share) — "
            "class weighting / PR-AUC recommended"
        )
    return {
        "needed": len(reasons) > 0,
        "total_missing": total_missing,
        "categorical_columns": cat_cols,
        "reasons": reasons,
    }


class RetrainTriggerRequest(BaseModel):
    dataset_path: str | None = None
    config_path: str | None = None
    force: bool = False
    min_samples: int = 10


class CloudSyncRequest(BaseModel):
    direction: str = Field(..., pattern="^(push|pull)$")
    model_id: str = Field(..., min_length=1)
    remote_uri: str = Field(..., min_length=1)


def create_studio_router(
    *,
    prod_dir: Path,
    tracking_uri: str = "sqlite:///mlflow.db",
    raw_data_dir: Path = Path("data/raw"),
    bundles_dir: Path = Path("artifacts/bundles"),
    eval_dir: Path = Path("artifacts/eval"),
    runs_config_dir: Path = Path("configs/runs"),
    monitoring_dir: Path | None = None,
) -> APIRouter:
    """Create API router for Studio Wizard, MLflow Explorer, Drift Ops, and Prod Registry."""
    router = APIRouter(prefix="/api", tags=["studio"])
    store = ModelBundleStore(prod_dir)
    is_default_prod = prod_dir.resolve() == Path("prod").resolve()
    hist_path = (
        eval_dir.parent / "jobs_history.json"
        if is_default_prod
        else prod_dir.parent / "jobs_history.json"
    )
    resolved_monitoring = (
        monitoring_dir
        if monitoring_dir is not None
        else (eval_dir.parent / "monitoring" if is_default_prod else prod_dir.parent / "monitoring")
    )
    job_registry = RunProgressRegistry(history_path=hist_path)

    @router.get("/models/catalog")
    def api_model_catalog(task_type: str | None = None) -> dict[str, Any]:
        return {
            "tabular_models": list_tabular_models(task_type),
            "registered_adapters": list_adapters(),
        }

    @router.get("/datasets")
    def list_datasets() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if raw_data_dir.exists():
            for p in sorted(raw_data_dir.iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    items.append(
                        {
                            "name": p.name,
                            "path": str(p),
                            "size_kb": round(p.stat().st_size / 1024, 1),
                            "format": p.suffix.lstrip("."),
                        }
                    )
        return {"datasets": items}

    @router.post("/profile")
    def api_profile(req: ProfileRequest) -> dict[str, Any]:
        try:
            profile = profile_dataset(
                req.dataset_path,
                target_column=req.target_column,
                group_column=req.group_column,
                max_rows=req.max_rows,
            )
            rec = recommend_configuration(
                profile,
                adapter=req.adapter,
                task_type=req.task_type,
                vram_gb=req.vram_gb,
            )
            previews = preview_dataset_cleaning(
                req.dataset_path,
                cleaning=rec.cleaning,
                target_column=req.target_column,
                group_column=req.group_column or rec.suggested_group_column,
                max_rows=req.max_rows,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return {
            "profile": profile.model_dump(mode="json"),
            "recommendation": rec.model_dump(mode="json"),
            "cleaning_preview": {k: v.model_dump(mode="json") for k, v in previews.items()},
            "preprocessing": _preprocessing_verdict(profile, req.target_column),
        }

    @router.post("/preview-cleaning")
    def api_preview_cleaning(req: CleaningPreviewRequest) -> dict[str, Any]:
        try:
            previews = preview_dataset_cleaning(
                req.dataset_path,
                cleaning=req.cleaning,
                target_column=req.target_column,
                group_column=req.group_column,
                max_rows=req.max_rows,
            )
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {"cleaning_preview": {k: v.model_dump(mode="json") for k, v in previews.items()}}

    def _build_compiled(req: CompileOrRunRequest) -> tuple[Any, str, str]:
        profile = profile_dataset(
            req.dataset_path,
            target_column=req.target_column,
            group_column=req.group_column,
            max_rows=req.max_rows,
        )
        rec = recommend_configuration(
            profile,
            adapter=req.adapter,
            task_type=req.task_type,
            vram_gb=req.vram_gb,
        )
        effective_cleaning = req.cleaning or rec.cleaning
        effective_group = req.group_column or rec.suggested_group_column
        previews = preview_dataset_cleaning(
            req.dataset_path,
            cleaning=effective_cleaning,
            target_column=req.target_column,
            group_column=effective_group,
            max_rows=req.max_rows,
        )
        compiled = compile_run_config(
            run_id=req.run_id,
            model_id=req.model_id,
            dataset_path=req.dataset_path,
            recommendation=rec,
            target_column=req.target_column,
            target_columns=req.target_columns,
            label_delimiter=req.label_delimiter,
            prompt_column=req.prompt_column,
            messages_column=req.messages_column,
            group_column=effective_group,
            time_column=req.time_column,
            entity_id_column=req.entity_id_column,
            max_rows=req.max_rows,
            split_strategy=req.split_strategy,
            test_size=req.test_size,
            val_size=req.val_size,
            n_splits=req.n_splits,
            cleaning=effective_cleaning,
            feature_engineering=req.feature_engineering,
            feature_selection=req.feature_selection,
            hyperparameters=req.hyperparameters,
            evaluation=req.evaluation,
            export=req.export,
            mlflow=MLflowConfig(
                tracking_uri=tracking_uri,
                experiment_name=f"forgeml-{req.model_id}",
            ),
            hardware=HardwareConfig(vram_gb=req.vram_gb),
            seed=req.seed,
            cleaning_preview=previews,
        )
        yaml_text = render_config_yaml(compiled)
        tmpl = Path("configs/templates") / f"{req.adapter}.yaml"
        diff_text = diff_config_yaml(yaml_text, reference_path=tmpl if tmpl.exists() else None)
        return compiled, yaml_text, diff_text

    @router.post("/compile")
    def api_compile(req: CompileOrRunRequest) -> dict[str, Any]:
        try:
            compiled, yaml_text, diff_text = _build_compiled(req)
            saved_path = None
            if req.save:
                saved_path = str(write_compiled_config(compiled, output_dir=runs_config_dir))
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {
            "yaml": yaml_text,
            "diff": diff_text,
            "user_overrides": compiled.metadata.user_overrides,
            "saved_path": saved_path,
        }

    @router.post("/run")
    def api_run(req: CompileOrRunRequest) -> dict[str, Any]:
        from pipelines.train_promote_flow import train_promote_flow

        try:
            compiled, yaml_text, _ = _build_compiled(req)
            saved_path = str(write_compiled_config(compiled, output_dir=runs_config_dir))
            result = train_promote_flow(
                compiled,
                bundle_root=bundles_dir,
                prod_root=prod_dir,
                eval_root=eval_dir,
            )
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {
            "saved_path": saved_path,
            "yaml": yaml_text,
            "result": result,
        }

    @router.post("/runs/start")
    def api_start_async_run(req: CompileOrRunRequest) -> dict[str, Any]:
        """Compile config and start the 4-stage pipeline in the background with live SSE updates."""
        from pipelines.train_promote_flow import train_promote_flow

        try:
            compiled, yaml_text, _ = _build_compiled(req)
            saved_path = str(write_compiled_config(compiled, output_dir=runs_config_dir))
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        tracker = job_registry.create(
            run_id=compiled.run_id,
            model_id=compiled.model_id,
            adapter=compiled.adapter,
        )
        tracker.saved_path = saved_path
        tracker.log(f"Compiled & saved {saved_path}; starting ForgeML pipeline...")

        def _worker() -> None:
            token = set_active_progress(tracker)
            try:
                result = train_promote_flow(
                    compiled,
                    bundle_root=bundles_dir,
                    prod_root=prod_dir,
                    eval_root=eval_dir,
                )
                tracker.complete(result)
            except Exception as exc:
                if tracker.status != "failed":
                    tracker.fail(str(exc))
            finally:
                reset_active_progress(token)

        thread = threading.Thread(target=_worker, name=f"forgeml-job-{tracker.job_id}", daemon=True)
        thread.start()

        return {
            "job_id": tracker.job_id,
            "run_id": compiled.run_id,
            "model_id": compiled.model_id,
            "saved_path": saved_path,
            "yaml": yaml_text,
            "status": tracker.status,
        }

    @router.post("/retrieval/build-pairs")
    def api_retrieval_build_pairs(req: RetrievalConfig) -> dict[str, Any]:
        """Run generic Stage-0 Blocking & Pairwise Featurization (TF-IDF, BM25, FAISS, Hybrid)."""
        try:
            _, summary = build_candidate_pairs(req)
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return summary.model_dump(mode="json")

    @router.post("/tournament/start")
    def api_start_tournament(req: TournamentRequest) -> dict[str, Any]:
        """Launch a multi-model, multi-preset, multi-split Auto-Tournament in the background."""
        run_label = req.run_prefix or f"{req.model_id}_tournament"
        tracker = job_registry.create(
            run_id=run_label,
            model_id=req.model_id,
            adapter="auto_tournament",
        )
        tracker.log(
            f"Starting Auto-Tournament ({req.task_type}, depth={req.depth}, "
            f"splits={req.split_schemes})..."
        )

        def _worker() -> None:
            token = set_active_progress(tracker)
            try:
                summary = run_auto_tournament(
                    req,
                    tracking_uri=tracking_uri,
                    runs_config_dir=runs_config_dir,
                    eval_root=eval_dir,
                    bundle_root=bundles_dir,
                    prod_root=prod_dir,
                    tracker=tracker,
                )
                promo = summary.promotion_result or {}
                tracker.complete(
                    {
                        "status": promo.get("status", "completed"),
                        "promoted": bool(promo.get("promoted", False)),
                        "model_id": req.model_id,
                        "mlflow_run_id": promo.get("mlflow_run_id"),
                        "stages": promo.get("stages", []),
                        "tournament": summary.model_dump(mode="json"),
                    }
                )
            except Exception as exc:
                if tracker.status != "failed":
                    tracker.fail(str(exc))
            finally:
                reset_active_progress(token)

        thread = threading.Thread(
            target=_worker, name=f"forgeml-tourney-{tracker.job_id}", daemon=True
        )
        thread.start()
        return {
            "job_id": tracker.job_id,
            "run_id": run_label,
            "model_id": req.model_id,
            "status": tracker.status,
        }

    @router.get("/jobs")
    def api_list_jobs() -> dict[str, Any]:
        return {"jobs": job_registry.list_jobs()}

    @router.get("/jobs/{job_id}")
    def api_get_job(job_id: str) -> dict[str, Any]:
        tracker = job_registry.get(job_id)
        if tracker is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        return tracker.snapshot()

    @router.get("/jobs/{job_id}/stream")
    async def api_stream_job(job_id: str) -> StreamingResponse:
        tracker = job_registry.get(job_id)
        if tracker is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")

        terminal_states = {
            "promoted",
            "rejected_by_gate",
            "completed",
            "dry_run_completed",
            "failed",
        }

        async def _event_gen() -> AsyncIterator[str]:
            last_version = -1
            ticks_since_send = 0
            while True:
                snap = tracker.snapshot()
                ver = int(snap.get("version", 0))
                if ver != last_version or ticks_since_send >= 4:
                    yield f"data: {json.dumps(snap, default=str)}\n\n"
                    last_version = ver
                    ticks_since_send = 0
                else:
                    ticks_since_send += 1

                if snap["status"] in terminal_states:
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/experiments")
    def api_experiments() -> dict[str, Any]:
        try:
            client = MlflowClient(tracking_uri=tracking_uri)
            exps = [e for e in client.search_experiments() if e.lifecycle_stage == "active"]
            output: list[dict[str, Any]] = []
            for exp in sorted(exps, key=lambda x: x.name):
                runs = client.search_runs([exp.experiment_id], max_results=200)
                if exp.name == "Default" and not runs:
                    continue
                output.append(
                    {
                        "experiment_id": exp.experiment_id,
                        "name": exp.name,
                        "run_count": len(runs),
                    }
                )
            return {"tracking_uri": tracking_uri, "experiments": output}
        except Exception as exc:
            return {"tracking_uri": tracking_uri, "experiments": [], "error": str(exc)}

    @router.get("/experiments/{experiment_id}/runs")
    def api_experiment_runs(experiment_id: str) -> dict[str, Any]:
        client = MlflowClient(tracking_uri=tracking_uri)
        runs = client.search_runs(
            [experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=100,
        )
        rows: list[dict[str, Any]] = []
        for run in runs:
            p = run.data.params
            m = run.data.metrics
            t = run.data.tags
            rows.append(
                {
                    "mlflow_run_id": run.info.run_id,
                    "run_id": p.get("run_id", run.info.run_name),
                    "model_id": p.get("model_id", "-"),
                    "adapter": p.get("adapter", "-"),
                    "task_type": p.get("task_type", "-"),
                    "status": t.get("forgeml.status", run.info.status),
                    "gate_passed": t.get("forgeml.gate_passed"),
                    "promoted": t.get("forgeml.promoted"),
                    "primary_metric": p.get("primary_metric", "-"),
                    "primary_score": m.get("primary_score"),
                    "baseline_score": m.get("baseline_score"),
                    "gate_delta": m.get("gate_delta"),
                    "test_f1_macro": m.get("test_f1_macro"),
                    "test_accuracy": m.get("test_accuracy"),
                    "test_roc_auc": m.get("test_roc_auc"),
                    "peak_vram_mb": m.get("peak_vram_mb", 0.0),
                    "start_time": run.info.start_time,
                    "end_time": run.info.end_time,
                }
            )
        return {"experiment_id": experiment_id, "runs": rows}

    @router.get("/runs/{mlflow_run_id}")
    def api_run_detail(mlflow_run_id: str) -> dict[str, Any]:
        client = MlflowClient(tracking_uri=tracking_uri)
        try:
            run = client.get_run(mlflow_run_id)
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        train_curve = [
            {"step": m.step, "value": m.value}
            for m in client.get_metric_history(mlflow_run_id, "train_loss_curve")
        ]
        val_curve = [
            {"step": m.step, "value": m.value}
            for m in client.get_metric_history(mlflow_run_id, "val_loss_curve")
        ]

        model_id = run.data.params.get("model_id", "")
        run_name = run.data.params.get("run_id", "")
        run_eval_dir = eval_dir / model_id / run_name
        plots: list[dict[str, str]] = []
        if (run_eval_dir / "plots").exists():
            for png in sorted((run_eval_dir / "plots").glob("*.png")):
                plots.append(
                    {
                        "name": png.stem.replace("_", " ").title(),
                        "filename": png.name,
                        "url": f"/api/runs/{mlflow_run_id}/plots/{png.name}",
                    }
                )

        eval_diff = None
        if (run_eval_dir / "eval_diff.json").exists():
            eval_diff = json.loads((run_eval_dir / "eval_diff.json").read_text(encoding="utf-8"))

        compiled_yaml = None
        cfg_file = runs_config_dir / f"{run_name}.yaml"
        if cfg_file.exists():
            compiled_yaml = cfg_file.read_text(encoding="utf-8")

        return {
            "mlflow_run_id": mlflow_run_id,
            "run_id": run_name,
            "model_id": model_id,
            "status": run.data.tags.get("forgeml.status", run.info.status),
            "gate_reason": run.data.tags.get("forgeml.gate_reason", ""),
            "params": dict(sorted(run.data.params.items())),
            "metrics": dict(sorted(run.data.metrics.items())),
            "tags": dict(sorted(run.data.tags.items())),
            "loss_curves": {"train": train_curve, "val": val_curve},
            "eval_diff": eval_diff,
            "plots": plots,
            "compiled_yaml": compiled_yaml,
        }

    @router.get("/runs/{mlflow_run_id}/plots/{filename}")
    def api_run_plot(mlflow_run_id: str, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
        client = MlflowClient(tracking_uri=tracking_uri)
        run = client.get_run(mlflow_run_id)
        model_id = run.data.params.get("model_id", "")
        run_name = run.data.params.get("run_id", "")
        plot_path = eval_dir / model_id / run_name / "plots" / filename
        if not plot_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plot not found.")
        return FileResponse(plot_path)

    @router.get("/monitoring/{model_id}/drift")
    def api_model_drift(
        model_id: str,
        window_size: int = 1000,
        min_samples: int = 10,
        psi_warn: float = 0.10,
        psi_alert: float = 0.25,
    ) -> dict[str, Any]:
        store.get(model_id)
        report = compute_drift_report(
            prod_dir=prod_dir,
            monitoring_dir=resolved_monitoring,
            model_id=model_id,
            window_size=window_size,
            min_samples=min_samples,
            psi_warn=psi_warn,
            psi_alert=psi_alert,
        )
        return report.model_dump(mode="json")

    @router.post("/monitoring/{model_id}/trigger-retrain")
    def api_trigger_retrain(model_id: str, req: RetrainTriggerRequest) -> dict[str, Any]:
        """Automated CT Retraining trigger when drift is detected (or forced on demand)."""
        from pipelines.train_promote_flow import train_promote_flow

        loaded = store.get(model_id)
        drift = compute_drift_report(
            prod_dir=prod_dir,
            monitoring_dir=resolved_monitoring,
            model_id=model_id,
            min_samples=req.min_samples,
        )
        if not req.force and not drift.retrain_recommended:
            return {
                "triggered": False,
                "reason": (
                    "Model drift is within healthy bounds; pass force=true to retrain anyway."
                ),
                "drift": drift.model_dump(mode="json"),
            }

        cfg_path: Path | None = Path(req.config_path) if req.config_path else None
        if cfg_path is None:
            run_id_prev = str(loaded.manifest.get("run_id", ""))
            candidate_yaml = runs_config_dir / f"{run_id_prev}.yaml"
            if candidate_yaml.exists():
                cfg_path = candidate_yaml
            else:
                matches = sorted(runs_config_dir.glob(f"*{model_id}*.yaml"))
                if matches:
                    cfg_path = matches[-1]
        if cfg_path is None or not cfg_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"No compiled run YAML found for '{model_id}'. "
                    "Provide 'config_path' to trigger automated CT retraining."
                ),
            )

        import time as _time

        base_cfg = load_config(cfg_path)
        ct_run_id = f"{base_cfg.model_id}_ct_{int(_time.time())}"
        ds_update = {"path": req.dataset_path} if req.dataset_path else {}
        retrain_cfg = base_cfg.model_copy(
            update={
                "run_id": ct_run_id,
                "dataset": base_cfg.dataset.model_copy(update=ds_update)
                if ds_update
                else base_cfg.dataset,
                "mlflow": base_cfg.mlflow.model_copy(update={"tracking_uri": tracking_uri}),
            }
        )

        tracker = job_registry.create(
            run_id=ct_run_id,
            model_id=model_id,
            adapter=retrain_cfg.adapter,
        )
        tracker.log(
            f"CT Retrain triggered (drift_status={drift.status}, force={req.force}) "
            f"using config {cfg_path.name}."
        )

        def _ct_worker() -> None:
            token = set_active_progress(tracker)
            try:
                res = train_promote_flow(
                    retrain_cfg,
                    bundle_root=bundles_dir,
                    prod_root=prod_dir,
                    eval_root=eval_dir,
                )
                tracker.complete(res)
            except Exception as exc:
                if tracker.status != "failed":
                    tracker.fail(str(exc))
            finally:
                reset_active_progress(token)

        threading.Thread(
            target=_ct_worker, name=f"forgeml-ct-{tracker.job_id}", daemon=True
        ).start()
        return {
            "triggered": True,
            "job_id": tracker.job_id,
            "run_id": ct_run_id,
            "model_id": model_id,
            "drift": drift.model_dump(mode="json"),
        }

    @router.post("/cloud/sync-bundle")
    def api_cloud_sync_bundle(req: CloudSyncRequest) -> dict[str, Any]:
        """Push or pull a promoted prod/<model_id>/ bundle to/from S3/GCS/MinIO or mirror."""
        try:
            if req.direction == "push":
                return sync_bundle_to_remote(
                    local_prod_dir=prod_dir,
                    model_id=req.model_id,
                    remote_uri=req.remote_uri,
                )
            return pull_bundle_from_remote(
                remote_uri=req.remote_uri,
                model_id=req.model_id,
                local_prod_dir=prod_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.get("/registry")
    def api_registry() -> dict[str, Any]:
        promoted = store.list_models()
        archived: list[dict[str, Any]] = []
        if bundles_dir.exists():
            for manifest_file in sorted(bundles_dir.glob("*/*/bundle_manifest.json")):
                try:
                    data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    archived.append(data)
                except Exception:
                    continue
        archived.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
        return {"promoted": promoted, "archived": archived}

    return router
