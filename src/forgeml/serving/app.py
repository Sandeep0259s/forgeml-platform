"""FastAPI serving layer with manifest-driven PredictionEnvelope & 422 schema validation."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from forgeml.config import TABULAR_ADAPTERS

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

        df = pd.DataFrame([{col: payload.get(col) for col in feature_cols}])
        raw_pred = pipeline.predict(df)[0]

        probabilities: dict[str, float] | None = None
        confidence: float | None = None
        if task_type == "multilabel_classification":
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

            if hasattr(pipeline, "predict_proba"):
                probs = np.asarray(pipeline.predict_proba(df)[0], dtype=float)
                labels = class_labels or [str(i) for i in range(len(probs))]
                probabilities = {
                    lbl: round(float(p), 6) for lbl, p in zip(labels, probs, strict=False)
                }
                confidence = round(float(np.max(probs)), 6)
        else:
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
) -> FastAPI:
    """Build the unified ForgeML Control Plane (MLflow-style Studio UI + Serving API)."""
    from forgeml.serving.studio_api import create_studio_router

    resolved_prod = Path(prod_dir or os.environ.get("FORGEML_PROD_DIR", "prod"))
    resolved_tracking = tracking_uri or os.environ.get(
        "FORGEML_TRACKING_URI", "sqlite:///mlflow.db"
    )
    store = ModelBundleStore(resolved_prod)

    api = FastAPI(
        title="ForgeML Control Plane & Serving API",
        version="0.1.0",
        description=(
            "Unified MLflow-style Control Plane (Wizard, Experiments, Prod Registry) "
            "and schema-validated FastAPI inference server."
        ),
    )
    api.state.bundle_store = store

    static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def studio_index() -> HTMLResponse:
        return HTMLResponse(static_index.read_text(encoding="utf-8"))

    api.include_router(
        create_studio_router(
            prod_dir=resolved_prod,
            tracking_uri=resolved_tracking,
        )
    )

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "prod_dir": str(resolved_prod),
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
        return _predict_single(loaded, payload)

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

        results = [_predict_single(loaded, item) for item in records]
        return BatchPredictionResponse(
            model_id=loaded.model_id,
            model_version=str(loaded.manifest.get("model_version", loaded.manifest.get("run_id"))),
            count=len(results),
            results=results,
        )

    return api


app = create_app()
