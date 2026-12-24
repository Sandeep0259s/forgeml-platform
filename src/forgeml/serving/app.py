"""FastAPI serving layer with manifest-driven PredictionEnvelope & 422 schema validation."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from forgeml.cloud import load_settings
from forgeml.config import (
    ANOMALY_ADAPTERS,
    CLUSTERING_ADAPTERS,
    MULTIMODAL_ADAPTERS,
    RANKING_ADAPTERS,
    TABULAR_ADAPTERS,
    VISION_ADAPTERS,
)
from forgeml.monitoring.drift import InferenceLogger
from forgeml.trainers.tabular_trainer import score_ood_record

HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


class PredictionEnvelope(BaseModel):
    """Standardized prediction response decoupled from frontend visualization logic."""

    prediction: Any
    probabilities: dict[str, float] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str
    task_type: str
    feature_contributions: dict[str, float] | None = None
    heatmap_uri: str | None = None
    citations: list[str] | None = None
    ood_score: float | None = None
    ood_warnings: list[str] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Standardized batch response wrapping PredictionEnvelope items."""

    model_id: str
    model_version: str
    count: int
    results: list[PredictionEnvelope]


@dataclass
class LoadedModelBundle:
    """In-memory cached production bundle loaded from prod/<model_id>/."""

    model_id: str
    bundle_dir: Path
    manifest: dict[str, Any]
    schema: dict[str, Any]
    viz_manifest: dict[str, Any]
    eval_summary: dict[str, Any]
    artifact: Any = None


def validate_payload_against_schema(
    payload: Any,
    schema: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate an incoming JSON object against a bundle's schema.json.

    Returns a list of structured validation error dicts (empty if valid).
    """
    errors: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return [
            {"loc": ["body"], "msg": "Input payload must be a JSON object.", "type": "dict_type"}
        ]

    properties: dict[str, dict[str, Any]] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])
    allow_extra = schema.get("additionalProperties", True)

    for field_name in required:
        if field_name not in payload:
            errors.append(
                {
                    "loc": ["body", field_name],
                    "msg": f"Missing required field '{field_name}'.",
                    "type": "missing",
                }
            )

    if allow_extra is False:
        for key in sorted(payload.keys()):
            if key not in properties:
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Unexpected extra field '{key}' is not allowed by model schema.",
                        "type": "extra_forbidden",
                    }
                )

    for key, val in payload.items():
        if key not in properties:
            continue
        spec = properties[key]
        expected_type = spec.get("type")
        nullable = bool(spec.get("nullable", False))

        if val is None:
            if not nullable:
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Field '{key}' cannot be null.",
                        "type": "none_not_allowed",
                    }
                )
            continue

        if expected_type == "number":
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Field '{key}' must be a finite number, got {type(val).__name__}.",
                        "type": "float_parsing",
                    }
                )
        elif expected_type == "integer":
            if isinstance(val, float) and math.isfinite(val) and val.is_integer():
                payload[key] = int(val)
            elif isinstance(val, bool) or not isinstance(val, int):
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Field '{key}' must be an integer, got {type(val).__name__}.",
                        "type": "int_parsing",
                    }
                )
        elif expected_type == "boolean":
            if not isinstance(val, bool):
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Field '{key}' must be a boolean, got {type(val).__name__}.",
                        "type": "bool_parsing",
                    }
                )
        elif expected_type == "string":
            if not isinstance(val, str):
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Field '{key}' must be a string, got {type(val).__name__}.",
                        "type": "string_type",
                    }
                )
            elif "minLength" in spec and len(val.strip()) < int(spec["minLength"]):
                errors.append(
                    {
                        "loc": ["body", key],
                        "msg": f"Field '{key}' must not be empty.",
                        "type": "string_too_short",
                    }
                )
        elif expected_type == "array" and (not isinstance(val, list) or not val):
            errors.append(
                {
                    "loc": ["body", key],
                    "msg": f"Field '{key}' must be a non-empty list.",
                    "type": "list_type",
                }
            )

    return errors


class ModelBundleStore:
    """Loads and caches promoted model bundles with automatic version reload on swap."""

    def __init__(self, prod_dir: str | Path) -> None:
        self.prod_dir = Path(prod_dir)
        self._cache: dict[str, LoadedModelBundle] = {}

    def list_models(self) -> list[dict[str, Any]]:
        if not self.prod_dir.exists():
            return []
        models: list[dict[str, Any]] = []
        for entry in sorted(self.prod_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            manifest_path = entry / "bundle_manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                models.append(
                    {
                        "model_id": manifest.get("model_id", entry.name),
                        "model_version": manifest.get("model_version", manifest.get("run_id")),
                        "adapter": manifest.get("adapter"),
                        "task_type": manifest.get("task_type"),
                        "primary_metric": manifest.get("primary_metric"),
                        "primary_score": manifest.get("primary_score"),
                        "promoted_at": manifest.get("created_at"),
                    }
                )
        return models

    def get(self, model_id: str) -> LoadedModelBundle:
        # Prevent path traversal on model_id
        if "/" in model_id or "\\" in model_id or ".." in model_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid model_id.")

        bundle_dir = self.prod_dir / model_id
        manifest_path = bundle_dir / "bundle_manifest.json"
        schema_path = bundle_dir / "schema.json"
        if not manifest_path.exists() or not schema_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Promoted model '{model_id}' not found in '{self.prod_dir}'.",
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached = self._cache.get(model_id)
        if cached is not None and cached.manifest.get("run_id") == manifest.get("run_id"):
            return cached

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        viz_path = bundle_dir / "viz_manifest.json"
        viz_manifest = json.loads(viz_path.read_text(encoding="utf-8")) if viz_path.exists() else {}
        eval_path = bundle_dir / "eval_summary.json"
        eval_summary = (
            json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        )

        artifact: Any = None
        joblib_path = bundle_dir / "model.joblib"
        if joblib_path.exists():
            artifact = joblib.load(joblib_path)

        loaded = LoadedModelBundle(
            model_id=model_id,
            bundle_dir=bundle_dir,
            manifest=manifest,
            schema=schema,
            viz_manifest=viz_manifest,
            eval_summary=eval_summary,
            artifact=artifact,
        )
        self._cache[model_id] = loaded
        return loaded


def _predict_single(bundle: LoadedModelBundle, payload: dict[str, Any]) -> PredictionEnvelope:
    task_type = str(bundle.manifest.get("task_type", "classification"))
    model_version = str(bundle.manifest.get("model_version", bundle.manifest.get("run_id", "v1")))
    adapter = str(bundle.manifest.get("adapter", ""))

    if adapter in TABULAR_ADAPTERS:
        if bundle.artifact is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Model artifact missing for '{bundle.model_id}'.",
            )
        pipeline = bundle.artifact["pipeline"]
        label_encoder = bundle.artifact.get("label_encoder")
        ml_classes: list[str] = bundle.artifact.get("multilabel_classes") or []
        feature_cols: list[str] = bundle.artifact["feature_columns"]
        decision_threshold: float = float(bundle.artifact.get("decision_threshold") or 0.5)
        ood_score, ood_warnings = score_ood_record(payload, bundle.artifact.get("ood_profile"))

        df = pd.DataFrame([{col: payload.get(col) for col in feature_cols}])
        probabilities: dict[str, float] | None = None
        confidence: float | None = None

        if task_type == "multilabel_classification":
            raw_pred = pipeline.predict(df)[0]
            arr = np.asarray(raw_pred, dtype=int)
            prediction: Any = [ml_classes[j] for j in range(len(ml_classes)) if arr[j] == 1]
            if hasattr(pipeline, "predict_proba"):
                try:
                    raw_p = pipeline.predict_proba(df)
                    if isinstance(raw_p, list):
                        probs_map: dict[str, float] = {}
                        for j, p_arr in enumerate(raw_p):
                            if j < len(ml_classes):
                                val = (
                                    float(p_arr[0, 1]) if p_arr.shape[1] > 1 else float(p_arr[0, 0])
                                )
                                probs_map[ml_classes[j]] = round(val, 6)
                        probabilities = probs_map
                        if probs_map:
                            confidence = round(max(probs_map.values()), 6)
                except Exception:
                    pass
        elif task_type == "classification":
            probs_arr: np.ndarray | None = None
            if hasattr(pipeline, "predict_proba"):
                probs_arr = np.asarray(pipeline.predict_proba(df)[0], dtype=float)
            if probs_arr is not None and len(probs_arr) == 2 and decision_threshold != 0.5:
                raw_pred = int(probs_arr[1] >= decision_threshold)
            else:
                raw_pred = pipeline.predict(df)[0]

            if label_encoder is not None:
                prediction = label_encoder.inverse_transform([raw_pred])[0]
                if hasattr(prediction, "item"):
                    prediction = prediction.item()
                class_labels = [
                    str(c.item() if hasattr(c, "item") else c) for c in label_encoder.classes_
                ]
            else:
                prediction = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
                class_labels = None

            if probs_arr is not None:
                labels = class_labels or [str(i) for i in range(len(probs_arr))]
                probabilities = {
                    lbl: round(float(p), 6) for lbl, p in zip(labels, probs_arr, strict=False)
                }
                confidence = round(float(np.max(probs_arr)), 6)
        else:
            raw_pred = pipeline.predict(df)[0]
            prediction = float(raw_pred)

        raw_contrib = bundle.eval_summary.get("feature_importance") or None
        feature_contributions = (
            {str(k): float(v) for k, v in raw_contrib.items()} if raw_contrib else None
        )
        return PredictionEnvelope(
            prediction=prediction,
            probabilities=probabilities,
            confidence=confidence,
            model_version=model_version,
            task_type=task_type,
            feature_contributions=feature_contributions,
            ood_score=ood_score if bundle.artifact.get("ood_profile") else None,
            ood_warnings=ood_warnings,
        )

    if adapter in ANOMALY_ADAPTERS + CLUSTERING_ADAPTERS + RANKING_ADAPTERS:
        if bundle.artifact is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Model artifact missing for '{bundle.model_id}'.",
            )
        pipeline = bundle.artifact["pipeline"]
        feature_cols = bundle.artifact["feature_columns"]
        ood_score, ood_warnings = score_ood_record(payload, bundle.artifact.get("ood_profile"))
        df = pd.DataFrame([{col: payload.get(col) for col in feature_cols}])
        probabilities = None
        confidence = None

        if adapter in ANOMALY_ADAPTERS:
            from forgeml.trainers.unsupervised_trainer import _anomaly_scores

            X_t = pipeline.named_steps["preprocessor"].transform(df)
            est = pipeline.named_steps["estimator"]
            raw_p = int(est.predict(X_t)[0])
            anom_s = float(_anomaly_scores(est, X_t)[0])
            prediction = "anomaly" if raw_p == -1 else "normal"
            probabilities = {"anomaly_score": round(anom_s, 6)}
        elif adapter in CLUSTERING_ADAPTERS:
            X_t = pipeline.named_steps["preprocessor"].transform(df)
            est = pipeline.named_steps["estimator"]
            prediction = int(est.predict(X_t)[0])
            if hasattr(est, "predict_proba"):
                probs_c = np.asarray(est.predict_proba(X_t)[0], dtype=float)
                probabilities = {f"cluster_{i}": round(float(p), 6) for i, p in enumerate(probs_c)}
                confidence = round(float(np.max(probs_c)), 6)
        else:
            prediction = round(float(pipeline.predict(df)[0]), 6)

        return PredictionEnvelope(
            prediction=prediction,
            probabilities=probabilities,
            confidence=confidence,
            model_version=model_version,
            task_type=task_type,
            ood_score=ood_score if bundle.artifact.get("ood_profile") else None,
            ood_warnings=ood_warnings,
        )

    if adapter in VISION_ADAPTERS + MULTIMODAL_ADAPTERS:
        if bundle.artifact is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Model artifact missing for '{bundle.model_id}'.",
            )
        pipeline = bundle.artifact["pipeline"]
        label_encoder = bundle.artifact.get("label_encoder")
        feature_cols = bundle.artifact["feature_columns"]
        ood_score, ood_warnings = score_ood_record(payload, bundle.artifact.get("ood_profile"))
        df = pd.DataFrame([{col: payload.get(col) for col in feature_cols}])
        is_reg = task_type in {"regression", "image_regression", "multimodal_regression"}
        raw_pred = pipeline.predict(df)[0]
        probabilities = None
        confidence = None
        if is_reg:
            prediction = round(float(raw_pred), 6)
        else:
            if label_encoder is not None:
                prediction = label_encoder.inverse_transform([raw_pred])[0]
                if hasattr(prediction, "item"):
                    prediction = prediction.item()
                class_labels = [str(c) for c in label_encoder.classes_]
            else:
                prediction = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
                class_labels = None
            if hasattr(pipeline, "predict_proba"):
                probs_v = np.asarray(pipeline.predict_proba(df)[0], dtype=float)
                labels = class_labels or [str(i) for i in range(len(probs_v))]
                probabilities = {
                    lbl: round(float(p), 6) for lbl, p in zip(labels, probs_v, strict=False)
                }
                confidence = round(float(np.max(probs_v)), 6)
        heatmap_uri = (
            f"/models/{bundle.model_id}/plots/gradcam_saliency.png"
            if (bundle.bundle_dir / "plots" / "gradcam_saliency.png").exists()
            else None
        )
        return PredictionEnvelope(
            prediction=prediction,
            probabilities=probabilities,
            confidence=confidence,
            model_version=model_version,
            task_type=task_type,
            heatmap_uri=heatmap_uri,
            ood_score=ood_score if bundle.artifact.get("ood_profile") else None,
            ood_warnings=ood_warnings,
        )

    if adapter == "qlora_sft":
        meta_path = bundle.bundle_dir / "qlora_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        base_model = meta.get("spec", {}).get("base_model", "qlora_sft")
        prompt_text = payload.get("prompt") or json.dumps(payload.get("messages", []))
        return PredictionEnvelope(
            prediction=(
                f"[{bundle.model_id}@{model_version}] Ready for LLM runtime "
                f"(base={base_model}, prompt_chars={len(str(prompt_text))})."
            ),
            probabilities=None,
            confidence=None,
            model_version=model_version,
            task_type=task_type,
            citations=[f"adapter:{bundle.model_id}/{model_version}"],
        )

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Serving runtime not implemented for adapter '{adapter}'.",
    )


def create_app(
    prod_dir: str | Path | None = None,
    tracking_uri: str | None = None,
    monitoring_dir: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Build the unified ForgeML Control Plane (MLflow-style Studio UI + Serving API)."""
    from forgeml.serving.studio_api import create_studio_router

    settings = load_settings()
    resolved_prod = Path(prod_dir or settings.prod_dir)
    resolved_tracking = tracking_uri or settings.tracking_uri
    if monitoring_dir is not None:
        resolved_monitoring = Path(monitoring_dir)
    elif prod_dir is not None and Path(prod_dir).resolve() != Path("prod").resolve():
        resolved_monitoring = resolved_prod.parent / "monitoring"
    else:
        resolved_monitoring = Path(settings.monitoring_dir)
    resolved_api_key = api_key if api_key is not None else settings.api_key

    store = ModelBundleStore(resolved_prod)
    inference_logger = InferenceLogger(resolved_monitoring)

    api = FastAPI(
        title="ForgeML Control Plane & Serving API",
        version="0.2.4",
        description=(
            "Unified MLflow-style Control Plane (Wizard, Experiments, Prod Registry, Drift Ops) "
            "and schema-validated FastAPI inference server."
        ),
    )
    api.state.bundle_store = store
    api.state.inference_logger = inference_logger

    if resolved_api_key:

        @api.middleware("http")
        async def api_key_guard(request: Request, call_next: Any) -> Any:
            path = request.url.path
            # Keep readiness probe, UI shell, and OpenAPI docs accessible; protect /predict & /api
            if path.startswith("/predict") or path.startswith("/api"):
                auth_header = request.headers.get("authorization", "")
                x_key = request.headers.get("x-api-key", "")
                bearer = (
                    auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
                )
                if bearer != resolved_api_key and x_key != resolved_api_key:
                    return JSONResponse(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        content={"detail": "Invalid or missing ForgeML API key."},
                    )
            return await call_next(request)

    static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def studio_index() -> HTMLResponse:
        return HTMLResponse(static_index.read_text(encoding="utf-8"))

    api.include_router(
        create_studio_router(
            prod_dir=resolved_prod,
            tracking_uri=resolved_tracking,
            monitoring_dir=resolved_monitoring,
        )
    )

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "prod_dir": str(resolved_prod),
            "auth_enabled": bool(resolved_api_key),
            "models": [m["model_id"] for m in store.list_models()],
        }

    @api.get("/models")
    def list_models() -> dict[str, Any]:
        return {"models": store.list_models()}

    @api.get("/models/{model_id}/schema")
    def get_model_schema(model_id: str) -> dict[str, Any]:
        return store.get(model_id).schema

    @api.get("/models/{model_id}/manifest")
    def get_model_manifest(model_id: str) -> dict[str, Any]:
        loaded = store.get(model_id)
        return {
            "bundle_manifest": loaded.manifest,
            "viz_manifest": loaded.viz_manifest,
        }

    @api.get("/models/{model_id}/plots/{plot_name}")
    def get_model_plot(model_id: str, plot_name: str) -> FileResponse:
        if "/" in plot_name or "\\" in plot_name or ".." in plot_name:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid plot name."
            )
        loaded = store.get(model_id)
        plot_path = loaded.bundle_dir / "plots" / plot_name
        if not plot_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Plot '{plot_name}' not found for model '{model_id}'.",
            )
        return FileResponse(plot_path)

    @api.post("/predict/{model_id}", response_model=PredictionEnvelope)
    async def predict(model_id: str, request: Request) -> PredictionEnvelope:
        loaded = store.get(model_id)
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=HTTP_422,
                detail=[
                    {"loc": ["body"], "msg": f"Invalid JSON body: {exc}", "type": "json_invalid"}
                ],
            ) from exc

        validation_errors = validate_payload_against_schema(payload, loaded.schema)
        if validation_errors:
            raise HTTPException(
                status_code=HTTP_422,
                detail=validation_errors,
            )
        t0 = time.perf_counter()
        envelope = _predict_single(loaded, payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        inference_logger.log_prediction(
            model_id=loaded.model_id,
            model_version=envelope.model_version,
            features=payload,
            prediction=envelope.prediction,
            confidence=envelope.confidence,
            ood_score=envelope.ood_score,
            latency_ms=elapsed_ms,
        )
        return envelope

    @api.post("/predict/{model_id}/batch", response_model=BatchPredictionResponse)
    async def predict_batch(model_id: str, request: Request) -> BatchPredictionResponse:
        loaded = store.get(model_id)
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=HTTP_422,
                detail=[
                    {"loc": ["body"], "msg": f"Invalid JSON body: {exc}", "type": "json_invalid"}
                ],
            ) from exc

        records = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(records, list) or not records:
            raise HTTPException(
                status_code=HTTP_422,
                detail=[
                    {
                        "loc": ["body"],
                        "msg": "Expected a non-empty JSON list or {'records': [...]} object.",
                        "type": "list_type",
                    }
                ],
            )

        all_errors: list[dict[str, Any]] = []
        for idx, item in enumerate(records):
            for err in validate_payload_against_schema(item, loaded.schema):
                all_errors.append({**err, "loc": ["body", idx, *err["loc"][1:]]})
        if all_errors:
            raise HTTPException(
                status_code=HTTP_422,
                detail=all_errors,
            )

        results: list[PredictionEnvelope] = []
        for item in records:
            t0 = time.perf_counter()
            env = _predict_single(loaded, item)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inference_logger.log_prediction(
                model_id=loaded.model_id,
                model_version=env.model_version,
                features=item,
                prediction=env.prediction,
                confidence=env.confidence,
                ood_score=env.ood_score,
                latency_ms=elapsed_ms,
            )
            results.append(env)
        return BatchPredictionResponse(
            model_id=loaded.model_id,
            model_version=str(loaded.manifest.get("model_version", loaded.manifest.get("run_id"))),
            count=len(results),
            results=results,
        )

    return api


app = create_app()
