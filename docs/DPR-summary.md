# ForgeML Detailed Project Report (DPR) — Engineering Reference

Source PDF: `/mnt/c/Users/golug/Downloads/ForgeML Detailed Project Report (DPR).pdf`

- **Codename:** `forgeml-platform`
- **Target Hardware:** ASUS ROG Strix · Ryzen 9 HX · 32 GB RAM · RTX 5070 Ti (12 GB VRAM)
- **SE Model:** Iterative & Incremental + MLOps CI/CD/CT

## Iterations & Acceptance Gates

| Iteration | Milestone Scope | Exit / Acceptance Gate |
|---|---|---|
| 1. Skeleton | Repo scaffold, Pydantic config schema, DVC init, local MLflow server, CLI stub | `pytest` passes on CPU; empty DAG logs a dry run to MLflow |
| 2. Profiler & Wizard | `profiler.py` dataset inspector, split/leakage checks, YAML compiler wizard | Detects missing splits, small cohorts, duplicates; outputs valid YAML |
| 3. Model Adapters | Registry pattern + `xgboost_clf` (tabular) and `qlora_sft` (small LLM) adapters | Both adapters train cleanly and log loss, metrics, and peak VRAM |
| 4. Eval Gate & Export | Baseline vs. candidate gatekeeper, ONNX/GGUF export, self-contained bundle | Worse candidate is automatically rejected; winner promoted to `/prod` |
| 5. Serving & Polish | FastAPI serving wrapper with manifest-driven output envelope + Docker Compose | `docker compose up` serves promoted model; schema mismatch returns 422 |

## Engineering Refinements Adopted (Pre-Iteration 2)

- **Product Isolation (`model_id`):** Added required `model_id` to `RunConfig` for isolated `prod/<model_id>/` promotion, baseline lookups, and `POST /predict/<model_id>` routing.
- **Local Environment (`conda ml`) & Blackwell Hardware:** Local `Makefile` targets run inside `conda` env `ml`; `pyproject.toml` pins `torch>=2.7` + `bitsandbytes>=0.45` (RTX 5070 Ti `sm_120` / CUDA 12.8) and `onnxruntime>=1.19` while keeping CI/Docker portable.
- **Dataset Schema Coverage:** Added explicit `train_path`/`val_path`/`test_path` for `pre_split` datasets, `prompt_column`/`messages_column` for `qlora_sft`, and `eval_loss` (`higher_is_better: false`) as default LLM gate metric.
- **Zero-Leakage Preprocessing Boundary:** Row-level deduplication and overlap/group leakage checks execute in Stage 1; statistical imputation (`median`/`mean`/`most_frequent`) is fit strictly on the training split inside Stage 2's bundled preprocessor.
- **Wizard UI & Export Pragmatism:** Standardized v1 Wizard on Streamlit (with interactive CLI fallback), and scoped GGUF export as an optional hook when local `llama.cpp` is configured.

## Post-v1 Roadmap

- **v2 — Auto-Tournament & Control Plane Expansion:**
  - **Auto-Benchmark / Model Tournament (`forgeml tournament` + UI mode):** Given a dataset and task type, automatically run all compatible adapters (`xgboost_clf`, `lightgbm_clf`, `catboost_clf`, `random_forest`, `logistic_reg`/MLP for tabular; multi-rank/base-model sweeps for LLM) across hyperparameter presets / Optuna trials under a strict **fair-evaluation guardrail** (one locked untouched held-out test set + identical K-Fold / Repeated Stratified or Group K-Fold CV splits across all candidates to avoid split-shopping bias), stream a live **Leaderboard** over SSE, and promote the single best model through Stage 3's gatekeeper.
  - **Vision Classification (`timm_vision` + Grad-CAM):** ConvNeXt / ResNet / Swin transfer learning + Grad-CAM overlays wired into `PredictionEnvelope.heatmap_uri`.
  - **Live LLM Runtime & Project #2 Gateway:** Automated LoRA merge + GGUF conversion via `llama.cpp` connected to the LLM Gateway & Proxy.
  - **Drift Detection & Continuous Training (CT):** Monitor live `/predict/<model_id>` distributions against `schema.json` and trigger retraining flows automatically.
- **v3 — Generative Vision:** Image generation adapters (`diffusion_lora` via `diffusers` + `peft`) with image-caption datasets, visual eval grids, and gallery-driven `viz_manifest.json`.
