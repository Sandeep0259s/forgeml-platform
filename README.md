# ForgeML: Guided Local MLOps Platform

Config-driven, reproducible training, dataset profiling, evaluation gating, and automated promotion pipeline calibrated for local GPU hardware (RTX 5070 Ti 12 GB VRAM / 32 GB RAM).

## Quickstart (`conda` env `ml`)

```bash
conda activate ml
make setup
make test
make dry-run
```

Profile a dataset or launch the Guided Setup Wizard:

```bash
forgeml profile data/raw/my_dataset.csv --target label
make wizard
```

Run the full 4-stage pipeline (Validate → Train → Eval & Gate → Bundle & Promote):

```bash
make run CONFIG=configs/runs/<run_id>.yaml
forgeml inspect-prod
```

Launch the unified **ForgeML Studio** (Guided Wizard + MLflow Experiments + Live Serving Playground + Prod Registry in one page at `http://127.0.0.1:5000`):

```bash
make ui          # http://127.0.0.1:5000 (single unified web app)
make serve       # optional standalone REST API at http://127.0.0.1:8000/docs
make docker-up   # MLflow + FastAPI via Docker Compose
```

## Serving Endpoints (`POST /predict/<model_id>`)

- `GET /health` — service health and loaded production models
- `GET /models` — list all promoted models in `prod/`
- `GET /models/{model_id}/schema` — strict input/output `schema.json`
- `GET /models/{model_id}/manifest` — `bundle_manifest.json` + `viz_manifest.json`
- `GET /models/{model_id}/plots/{plot_name}` — evaluation plots (ROC, PR, confusion matrix, loss)
- `POST /predict/{model_id}` — returns standardized `PredictionEnvelope` (HTTP `422` on schema mismatch)
- `POST /predict/{model_id}/batch` — batch inference returning `BatchPredictionResponse`

## Iteration Roadmap

- [x] **Iteration 1 — Skeleton:** Repo scaffold, Pydantic config schema, DVC init, local MLflow SQLite tracking, Prefect dry-run DAG, CLI stub, CI workflow.
- [x] **Iteration 2 — Profiler & Wizard:** `profiler.py` dataset inspector, split/leakage checks, Stage 1 validation/cleaning, YAML compiler & Streamlit/CLI wizard.
- [x] **Iteration 3 — Model Adapters:** Adapter registry + `xgboost_clf` (tabular, train-only bundled preprocessor) and `qlora_sft` (small LLM 4-bit QLoRA + VRAM tracking).
- [x] **Iteration 4 — Eval Gate & Export:** Candidate vs. baseline gatekeeper, plots/SHAP/importances, ONNX + LoRA/GGUF export hooks, self-contained bundle (`schema.json`, `viz_manifest.json`), atomic `prod/<model_id>/` promotion.
- [x] **Iteration 5 — Serving & Polish:** FastAPI `PredictionEnvelope` serving layer (`POST /predict/<model_id>`, strict 422 schema validation, hot-reload on promotion) + Docker Compose.
