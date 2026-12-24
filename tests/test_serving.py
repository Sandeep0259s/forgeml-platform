"""Integration tests for Iteration 5 FastAPI serving layer & 422 schema validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier

from forgeml.config import RunConfig
from forgeml.serving.app import PredictionEnvelope, create_app
from pipelines.train_promote_flow import train_promote_flow


class _ServingTestEstimator(BaseEstimator):
    def __init__(self, max_iter: int = 20, seed: int = 42) -> None:
        self.max_iter = max_iter
        self.seed = seed
        self._model = HistGradientBoostingClassifier(max_iter=max_iter, random_state=seed)

    def fit(
        self,
        X: Any,
        y: Any,
        eval_set: list[tuple[Any, Any]] | None = None,
        verbose: bool = False,
    ) -> _ServingTestEstimator:
        self._model.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._model.predict_proba(X)


def _promote_tabular_model(
    tmp_path: Path,
    *,
    run_id: str,
    prod_root: Path,
    min_improvement: float = 0.0,
) -> None:
    rng = np.random.default_rng(42)
    n = 120
    alt = rng.normal(35.0, 12.0, size=n)
    ast = rng.normal(30.0, 10.0, size=n)
    sex = rng.choice(["M", "F"], size=n)
    risk = np.where((alt + ast) > 65.0, "high_risk", "low_risk")
    csv_path = tmp_path / "liver_serving.csv"
    pd.DataFrame({"alt": alt, "ast": ast, "sex": sex, "risk": risk}).to_csv(csv_path, index=False)

    cfg = RunConfig.model_validate(
        {
            "run_id": run_id,
            "model_id": "liver_risk",
            "adapter": "xgboost_clf",
            "dataset": {"path": str(csv_path), "target_column": "risk"},
            "evaluation": {
                "primary_metric": "f1_macro",
                "min_improvement": min_improvement,
                "higher_is_better": True,
            },
            "export": {"format": "joblib"},
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path / 'serving_mlflow.db'}",
                "experiment_name": "serving-tests",
            },
        }
    )
    res = train_promote_flow(
        cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=prod_root,
        trainer_kwargs={"estimator_factory": lambda c, **_: _ServingTestEstimator(seed=c.seed)},
    )
    assert res["promoted"] is True


def test_serving_endpoints_envelope_422_and_hot_reload(tmp_path: Path) -> None:
    prod_root = tmp_path / "prod"
    _promote_tabular_model(tmp_path, run_id="liver_v1", prod_root=prod_root)

    api = create_app(prod_dir=prod_root)
    client = TestClient(api)

    # Health & discovery endpoints + unified Control Plane UI
    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "ForgeML" in index_res.text

    reg_res = client.get("/api/registry")
    assert reg_res.status_code == 200
    assert any(m["model_id"] == "liver_risk" for m in reg_res.json()["promoted"])

    health = client.get("/health")
    assert health.status_code == 200
    assert "liver_risk" in health.json()["models"]

    models_res = client.get("/models")
    assert models_res.status_code == 200
    assert models_res.json()["models"][0]["model_version"] == "liver_v1"

    schema_res = client.get("/models/liver_risk/schema")
    assert schema_res.status_code == 200
    assert schema_res.json()["required"] == ["alt", "ast", "sex"]

    manifest_res = client.get("/models/liver_risk/manifest")
    assert manifest_res.status_code == 200
    assert manifest_res.json()["viz_manifest"]["prediction_view"]["primary_component"] == (
        "probability_bars"
    )

    plot_res = client.get("/models/liver_risk/plots/confusion_matrix.png")
    assert plot_res.status_code == 200
    assert plot_res.headers["content-type"] == "image/png"

    # Valid prediction -> standardized PredictionEnvelope
    pred_res = client.post("/predict/liver_risk", json={"alt": 55.0, "ast": 48.0, "sex": "M"})
    assert pred_res.status_code == 200, pred_res.text
    envelope = PredictionEnvelope.model_validate(pred_res.json())
    assert envelope.prediction in {"high_risk", "low_risk"}
    assert envelope.model_version == "liver_v1"
    assert envelope.task_type == "classification"
    assert envelope.probabilities is not None
    assert envelope.confidence is not None
    assert 0.0 <= envelope.confidence <= 1.0

    # Schema mismatch cases MUST return HTTP 422
    missing_field = client.post("/predict/liver_risk", json={"alt": 55.0, "ast": 48.0})
    assert missing_field.status_code == 422

    extra_field = client.post(
        "/predict/liver_risk",
        json={"alt": 55.0, "ast": 48.0, "sex": "M", "unexpected": 123},
    )
    assert extra_field.status_code == 422

    wrong_type = client.post(
        "/predict/liver_risk",
        json={"alt": "not_a_number", "ast": 48.0, "sex": "M"},
    )
    assert wrong_type.status_code == 422

    bool_as_number = client.post(
        "/predict/liver_risk",
        json={"alt": True, "ast": 48.0, "sex": "M"},
    )
    assert bool_as_number.status_code == 422

    null_non_nullable = client.post(
        "/predict/liver_risk",
        json={"alt": None, "ast": 48.0, "sex": "M"},
    )
    assert null_non_nullable.status_code == 422

    # Unknown model_id -> 404
    unknown = client.post("/predict/nonexistent_model", json={"alt": 1.0})
    assert unknown.status_code == 404

    # Batch inference (valid & 422 invalid)
    batch_ok = client.post(
        "/predict/liver_risk/batch",
        json={
            "records": [
                {"alt": 55.0, "ast": 48.0, "sex": "M"},
                {"alt": 18.0, "ast": 15.0, "sex": "F"},
            ]
        },
    )
    assert batch_ok.status_code == 200
    assert batch_ok.json()["count"] == 2

    batch_bad = client.post(
        "/predict/liver_risk/batch",
        json={"records": [{"alt": 55.0, "ast": 48.0, "sex": "M"}, {"alt": "bad"}]},
    )
    assert batch_bad.status_code == 422

    # Hot-reload after promoting liver_v2 atomically
    _promote_tabular_model(tmp_path, run_id="liver_v2", prod_root=prod_root, min_improvement=0.0)
    pred_v2 = client.post("/predict/liver_risk", json={"alt": 55.0, "ast": 48.0, "sex": "M"})
    assert pred_v2.status_code == 200
    assert pred_v2.json()["model_version"] == "liver_v2"


def test_serving_qlora_llm_bundle_and_422_validation(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "inst.jsonl"
    samples = [{"prompt": f"Summarize #{i}", "response": f"Summary #{i}"} for i in range(20)]
    jsonl_path.write_text("\n".join(json.dumps(s) for s in samples), encoding="utf-8")

    prod_root = tmp_path / "prod"
    cfg = RunConfig.model_validate(
        {
            "run_id": "llm_serve_v1",
            "model_id": "clinical_llm",
            "adapter": "qlora_sft",
            "task_type": "text_generation",
            "dataset": {
                "path": str(jsonl_path),
                "prompt_column": "prompt",
                "target_column": "response",
            },
            "cleaning": {"drop_duplicates": True, "missing_strategy": "drop"},
            "evaluation": {"primary_metric": "eval_loss", "higher_is_better": False},
            "export": {"format": "gguf"},
            "mlflow": {
                "tracking_uri": f"sqlite:///{tmp_path / 'llm_serve_mlflow.db'}",
                "experiment_name": "serving-llm-tests",
            },
        }
    )

    def _backend(**_: Any) -> dict[str, Any]:
        return {"train_loss": 0.9, "eval_loss": 1.0, "peak_vram_mb": 3200.0, "log_history": []}

    res = train_promote_flow(
        cfg,
        processed_root=tmp_path / "processed",
        artifact_root=tmp_path / "models",
        eval_root=tmp_path / "eval",
        bundle_root=tmp_path / "bundles",
        prod_root=prod_root,
        trainer_kwargs={"backend": _backend},
    )
    assert res["promoted"] is True

    client = TestClient(create_app(prod_dir=prod_root))
    ok = client.post("/predict/clinical_llm", json={"prompt": "Summarize patient labs."})
    assert ok.status_code == 200
    env = PredictionEnvelope.model_validate(ok.json())
    assert env.model_version == "llm_serve_v1"
    assert env.task_type == "text_generation"
    assert env.citations == ["adapter:clinical_llm/llm_serve_v1"]

    empty_prompt = client.post("/predict/clinical_llm", json={"prompt": "   "})
    assert empty_prompt.status_code == 422

    missing_prompt = client.post("/predict/clinical_llm", json={"wrong_key": "hi"})
    assert missing_prompt.status_code == 422


def test_live_progress_tracker_and_jobs_api(tmp_path: Path) -> None:
    from forgeml.progress import RunProgressRegistry

    reg = RunProgressRegistry()
    prog = reg.create(run_id="demo_v1", model_id="demo_m", adapter="xgboost_clf")
    prog.start_stage(1, "Validating dataset...")
    prog.finish_stage(1, "Validated 100 rows")
    prog.start_stage(2, "Training xgboost_clf...")
    prog.record_step(step=5, total_steps=10, train_loss=0.42, val_loss=0.45, detail="Round 5/10")
    snap = prog.snapshot()

    assert snap["progress_pct"] > 40.0
    assert snap["current_step"] == 5
    assert snap["total_steps"] == 10
    assert snap["live_loss"][-1]["train_loss"] == 0.42
    assert snap["live_loss"][-1]["val_loss"] == 0.45
    assert snap["stages"][0]["status"] == "completed"
    assert snap["stages"][1]["status"] == "running"

    client = TestClient(create_app(prod_dir=tmp_path / "prod"))
    jobs_res = client.get("/api/jobs")
    assert jobs_res.status_code == 200
    assert jobs_res.json()["jobs"] == []
    assert client.get("/api/jobs/nonexistent").status_code == 404
