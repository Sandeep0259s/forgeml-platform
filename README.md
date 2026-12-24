# ForgeML: Guided Local MLOps Platform

Config-driven, reproducible training, dataset profiling, evaluation gating, and automated promotion pipeline calibrated for local GPU hardware (RTX 5070 Ti 12 GB VRAM / 32 GB RAM).

## Quickstart

```bash
make setup
make test
make dry-run
```

Launch local MLflow UI:

```bash
make mlflow
```

## Iteration Roadmap

- [x] **Iteration 1 — Skeleton:** Repo scaffold, Pydantic config schema, DVC init, local MLflow SQLite tracking, Prefect dry-run DAG, CLI stub, CI workflow.
- [x] **Iteration 2 — Profiler & Wizard:** `profiler.py` dataset inspector, split/leakage checks, Stage 1 validation/cleaning, YAML compiler & Streamlit/CLI wizard.
- [x] **Iteration 3 — Model Adapters:** Adapter registry + `xgboost_clf` (tabular, train-only bundled preprocessor) and `qlora_sft` (small LLM 4-bit QLoRA + VRAM tracking).
- [ ] **Iteration 4 — Eval Gate & Export:** Candidate vs. baseline gatekeeper, ONNX/GGUF export, self-contained bundle.
- [ ] **Iteration 5 — Serving & Polish:** FastAPI `PredictionEnvelope` serving layer + Docker Compose.
