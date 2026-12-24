# ForgeML — Guided Local MLOps Control Plane (`v1.0.0`)

**ForgeML** is a config-driven, zero-leakage local MLOps platform for dataset profiling, automated feature engineering & selection, multi-model **Auto-Tournament** benchmarking, evaluation gating, atomic model promotion, and schema-validated live serving — calibrated for local GPU workstations (tested on NVIDIA RTX 5070 Ti 12 GB VRAM / 32 GB RAM).

---

## Key Capabilities (`v1.0.0`)

- **Unified Control Plane on Port `5000`:** Single MLflow-style Dark/Light web UI combining **Experiments Explorer**, **Guided Setup Wizard**, **Auto-Tournament**, **Live Training Monitor (SSE)** with persistent job history, **Serving Playground**, and **Production Registry (`prod/`)**.
- **All 12 Built-In Supervised Tabular Model Families + Unlimited Custom Plugins:**
  - **Linear:** `linear` (Logistic / Ridge / Lasso / ElasticNet)
  - **Probabilistic:** `naive_bayes` (GaussianNB)
  - **Instance / Kernel:** `knn`, `svm` (RBF `SVC`/`SVR`, auto-scales to calibrated `LinearSVC`/`LinearSVR` above 15k rows)
  - **Trees & Ensembles:** `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting` (HistGradientBoosting)
  - **GBDT Libraries:** `xgboost` (CUDA/CPU), `lightgbm` (thread-optimized), `catboost`
  - **Neural Network:** `mlp` (MLPClassifier / MLPRegressor)
  - **Small LLM Fine-Tuning:** `qlora_sft` (4-bit NF4 QLoRA via `transformers` + `peft` + `trl` with live VRAM telemetry)
  - **Unlimited Extensibility:** Run any installed scikit-learn–compatible estimator via `adapter: "custom"` (`class_path` + `params`), or drop a `BaseTrainer` subclass into `custom_adapters/*.py` for automatic discovery.
- **All 4 Tabular Problem Types + Text SFT:** Binary Classification, Multiclass Classification, Multi-Label Classification (delimited single-column or multi-column targets), Regression, and Instruction SFT.
- **Zero-Leakage Feature Audit, Engineering & Selection:**
  - Automated **Feature Audit** flags constant columns, high-missing columns, collinear pairs (`r >= 0.95`), ID-like columns, skewed numeric distributions, and candidate anti-leakage group columns.
  - Every scaler (`auto`, `standard`, `robust`, `minmax`), skew transform (`log1p`, `yeo_johnson`), encoder (`onehot`, `ordinal`, `frequency`), datetime expander, missingness indicator, collinearity filter, and selector (`mutual_info`, `l1`, `model_importance`) is fit strictly on training folds and bundled directly inside the serving artifact.
- **Fair Multi-Model, Multi-Param & Multi-Split Auto-Tournament:**
  - Locks one untouched 20% holdout test set and evaluates all selected built-in + custom models, presets, or custom parameter grids across identical shared split schemes (`cv_5fold`, `cv_3fold`, `holdout_80_20`, `holdout_70_30`, `train_val_test_70_15_15`, plus `GroupKFold` / `GroupShuffleSplit` anti-leakage).
  - Streams live `mean ± std` leaderboard rankings over Server-Sent Events (SSE) and automatically evaluates, gates, and promotes the #1 winner.
- **4-Stage Reproducible Pipeline & Strict Serving:**
  1. **Stage 1 — Validate & Clean:** SHA-256 / DVC hashing, hard cross-split duplicate & group leakage failure (`DataValidationError`), and deterministic splitting.
  2. **Stage 2 — Train Adapter:** Live SSE progress & loss curves, MLflow SQLite logging, VRAM tracking.
  3. **Stage 3 — Eval & Promotion Gate:** SHAP feature attributions, task-specific PNG plots (ROC/PR/Confusion Matrix/Per-Label F1/Residuals/Actual vs. Predicted/Loss Curves), and candidate-vs-baseline promotion gate (worse candidates are rejected without touching `prod/`).
  4. **Stage 4 — Atomic Bundle & Live Serving:** Self-contained `prod/<model_id>/` bundle (`model.joblib`, `schema.json`, `viz_manifest.json`, `bundle_manifest.json`, plots, ONNX/GGUF hooks) hot-reloaded on `POST /predict/<model_id>` with strict HTTP `422` schema validation.

---

## Quickstart (`conda` env `ml`)

```bash
conda activate ml
pip install -e ".[dev,serving,tabular]"   # add ",llm" for QLoRA 4-bit SFT
pytest -q                                  # 58 unit & integration tests
```

Launch the unified **ForgeML Control Plane & Serving API** at **`http://127.0.0.1:5000`**:

```bash
forgeml ui --prod-dir prod --host 127.0.0.1 --port 5000
```

### CLI Examples

```bash
# Inspect dataset schema, missingness, feature audit & split guardrails
forgeml profile data/raw/my_dataset.csv --target label

# Run a fair multi-model, multi-split Auto-Tournament and promote the #1 winner
forgeml tournament \
  --dataset data/raw/my_dataset.csv \
  --model-id my_model \
  --target label \
  --task classification \
  --depth balanced \
  --splits cv_5fold,holdout_70_30

# Execute a compiled run YAML directly
forgeml run configs/runs/<run_id>.yaml

# List all registered adapters & inspect promoted production models
forgeml list-adapters
forgeml inspect-prod
```

---

## Verified Real-World Benchmarks (`v1.0.0`)

All runs executed end-to-end inside `conda` env `ml` through ForgeML's live API, Auto-Tournament, Stage 3 gate, and Serving API:

| Benchmark | Size & Task | Auto-Tournament Winner | Score (`mean ± std`) |
|---|---|---|---|
| **Amazon ML Challenge 2026** *(Business Entity Resolution)* | `115,854` pairs (6k S1 groups, 2k untouched val entities) · Group-Aware Binary | **CatBoost** *(10 models in `76.4s`)* | Group F1 `0.9900 ± 0.0004` · Official Macro $F_{0.5}$ **`0.9767`** |
| **Adult Census Income (UCI)** | `48,842` rows · Large Mixed Binary | **LightGBM** | F1-Macro **`0.8128 ± 0.0027`** |
| **Forest CoverType (UCI)** | `50,000` rows × 55 cols · Large 7-Class Multiclass | **LightGBM** *(3 GBDTs in `25.1s`)* | F1-Macro **`0.7923 ± 0.0018`** |
| **California Housing** | `20,640` rows · Large Regression | **LightGBM** | RMSE **`0.4723 ± 0.0045`** |
| **IoT Telemetry Multi-Label** | `20,000` rows · 5-Tag Multi-Label + Dirty Features | **Random Forest** | F1-Macro **`0.9989 ± 0.0003`** |
| **Wine (UCI)** | `178` rows · 3-Class Multiclass *(12 models + Custom AdaBoost)* | **SVM** | F1-Macro **`0.9887 ± 0.0160`** |
| **Diabetes (UCI)** | `442` rows · Small Regression *(all 11 models)* | **Linear Ridge** | RMSE **`56.22 ± 2.87`** |
| **Clinical Q&A Instructions** | `120` rows · `SmolLM2-135M-Instruct` 4-bit NF4 QLoRA | **`qlora_sft`** | `297 MB` peak VRAM · `58` live SSE events |

---

## REST API Reference (`http://127.0.0.1:5000`)

### Serving & Inference
- `GET /health` — server health and live `prod/` model IDs
- `GET /models` — list all promoted production models
- `GET /models/{model_id}/schema` — input/output `schema.json`
- `GET /models/{model_id}/manifest` — `bundle_manifest.json` + `viz_manifest.json`
- `GET /models/{model_id}/plots/{plot_name}` — bundled evaluation PNG plots
- `POST /predict/{model_id}` — returns standardized `PredictionEnvelope` (strict HTTP `422` on schema mismatch)
- `POST /predict/{model_id}/batch` — batch inference (`BatchPredictionResponse`)

### Control Plane & Auto-Tournament
- `GET /api/models/catalog?task_type=...` — built-in model families, presets & registered custom plugins
- `POST /api/profile` — dataset profiling, automated Feature Audit & hardware-aware recommendations
- `POST /api/preview-cleaning` — train-only cleaning preview row counts
- `POST /api/compile` — compile run YAML + template diff
- `POST /api/runs/start` — launch single-model 4-stage pipeline with live SSE
- `POST /api/tournament/start` — launch multi-model, multi-param, multi-split Auto-Tournament with live SSE
- `GET /api/jobs` & `GET /api/jobs/{job_id}/stream` — persistent job history & real-time SSE telemetry
- `GET /api/experiments`, `GET /api/experiments/{id}/runs`, `GET /api/runs/{id}`, `GET /api/registry`

---

## Roadmap (`v2` & `v3`)

See **[docs/ROADMAP.md](docs/ROADMAP.md)** for the full milestone breakdown:
- **v2.1:** Native Free-Text & Multilingual Embedding columns (`features.py`), Time-Series causality (`TimeSeriesSplit` + lag/rolling features), and Out-of-Core DuckDB/Polars/Parquet ingestion for 10M–100M+ rows.
- **v2.2:** Asymmetric costs / $F_\beta$ / SMAPE / calibration & threshold optimization, Slice-Based & OOD evaluation gates, Unsupervised Anomaly Detection & Clustering, and Learning-to-Rank (`NDCG@K` / `MRR`).
- **v2.3:** Declarative Multi-Table Joins & generic Two-Stage `Retrieve → Rerank` pipelines (FAISS/BM25 blocking), plus Vision (`timm_vision`) & Unified Multimodal Fusion.
- **v2.4:** Optuna Bayesian HPO & Stacking Ensembles, p99 Latency Gate, Live Drift Monitoring & Continuous Training (CT), and Canary/Shadow Serving Gateway.
- **v3:** Generative Vision / Diffusion LoRA adapters calibrated for 12 GB VRAM.
