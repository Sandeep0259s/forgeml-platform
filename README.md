# ForgeML — Universal Local & Cloud MLOps Control Plane (`v2.4`)

**ForgeML** is a config-driven, zero-leakage local-and-cloud MLOps platform for dataset profiling, out-of-core DuckDB/Polars ingestion, native free-text/multilingual/time-series/relational feature pipelines, **Auto-Tournament + Optuna Bayesian HPO + OOF Stacking Ensembles**, asymmetric-cost/latency/slice evaluation gating, live PSI/KS drift monitoring & CT retraining, atomic model promotion, and schema-validated serving — calibrated for both local GPU workstations (tested on NVIDIA RTX 5070 Ti 12 GB VRAM / 32 GB RAM) and Docker/Cloud GPU VMs.

---

## Key Capabilities (`v2.4` — 30 Registered Adapters)

- **Unified Control Plane on Port `5000`:** Single MLflow-style Dark/Light web UI combining **Experiments Explorer**, **Guided Setup Wizard**, **Auto-Tournament** (with Optuna HPO & OOF Stacking), **Live Training Monitor (SSE)** with persistent job history, **Serving Playground**, **Live Drift Ops**, and **Production Registry (`prod/`)**.
- **All 12 Built-In Supervised Tabular Model Families + Stacking Ensemble + Unlimited Custom Plugins:**
  - **Linear / Probabilistic / Kernel / Trees / GBDT / MLP:** `linear`, `naive_bayes`, `knn`, `svm` (auto-scales to calibrated `LinearSVC`/`LinearSVR` above 15k rows), `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting`, `xgboost` (CUDA/CPU), `lightgbm`, `catboost`, `mlp`, **`stacking_ensemble`** (OOF Stacking & Soft-Blending).
  - **Learning-to-Rank (`learning_to_rank`):** `xgb_ranker`, `lgbm_ranker`, `catboost_ranker`, `sklearn_ranker` optimizing `NDCG@5/10`, `MRR`, `MAP@10`, `Recall@10`.
  - **Unsupervised Anomaly Detection & Clustering:** `isolation_forest`, `lof`, `one_class_svm`, PyTorch/PCA `autoencoder`, `kmeans`, `hdbscan`, `gmm`.
  - **Vision, Multimodal Fusion & Small LLM SFT:** `timm_vision` + Grad-CAM saliency heatmaps, `multimodal_fusion` (tabular + free-text + image), and `qlora_sft` (4-bit NF4 QLoRA).
  - **Unlimited Extensibility:** `adapter: "custom"` (`class_path` + `params`) or drop `BaseTrainer` plugins into `custom_adapters/*.py`.
- **Real-World Data Primitives (`v2.1–v2.3`):**
  - **Native Free-Text & Multilingual Columns:** Word+char TF-IDF + SVD or GPU Sentence-Transformers embeddings bundled inside serving pipelines.
  - **Causal Time-Series (`time_column`):** Expanding `TimeSeriesSplit`, chronological holdout, causal lags/rolling windows, cyclical calendar features, and temporal leakage guardrails.
  - **Out-of-Core Engine:** DuckDB / Polars / Parquet & remote URI (`http://`, `s3://`, `hf://`) ingestion.
  - **Declarative Multi-Table Joins & Two-Stage `Retrieve → Rerank`:** `DatasetConfig.joins` with 1-to-many aggregations + `POST /api/retrieval/build-pairs` (`tfidf_char`, `bm25`, `faiss_dense`, `hybrid`).
- **Decision Quality, SLA Gating, Live Drift & Cloud Portability (`v2.2–v2.4`):**
  - **Asymmetric Costs & Calibration:** $F_{0.5}$, $F_2$, `smape`, `rmsle`, `recall_at_1pct_fpr`, `expected_cost`, Platt/Isotonic calibration, OOF threshold tuning, slice evaluation + `min_slice_score` worst-slice gate, OOD scoring, and **`max_p99_latency_ms` SLA gate**.
  - **Live Drift Monitoring & Automated CT:** Reference stats captured in every promoted bundle; live predictions logged to JSONL; `GET /api/monitoring/{model_id}/drift` (PSI + KS + OOD + live p99) and `POST /api/monitoring/{model_id}/trigger-retrain`.
  - **Docker & Cloud Ready:** `Dockerfile` (CPU), `Dockerfile.gpu` (CUDA 12.4), one-command `docker-compose.yml`, `FORGEML_*` env vars, optional `FORGEML_API_KEY` Bearer/`X-API-Key` auth, and `forgeml sync-bundle push|pull` (S3/GCS/MinIO via `fsspec`).

---

## Quickstart (`conda` env `ml`)

```bash
conda activate ml
pip install -e ".[dev,serving,tabular,data,hpo,cloud]"   # add ",embeddings,vision,llm" for GPU extras
pytest -q                                                # 71 unit & integration tests
```

### One-Command Docker & Cloud Deployment

```bash
cp .env.example .env                        # set FORGEML_API_KEY / FORGEML_REMOTE_BUNDLE_URI for cloud VMs
docker compose up --build -d                # CPU Control Plane + Serving on :5000
# For CUDA GPU VMs: FORGEML_DOCKERFILE=Dockerfile.gpu docker compose up --build -d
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
